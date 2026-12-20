"""Partition user requests. Never ask a model to renumber or merge claims."""
import re
from retrieval import terms

INTERROGATIVE = r"(?:what|where|which|who|when|why|how|did|does|is|are|explain|describe|identify|list|summari[sz]e)"
TOPICS = {
    "objective": "Objective", "goal": "Objective", "aim": "Objective",
    "method": "Method", "methodologies": "Method", "methodology": "Method", "approach": "Method",
    "architecture": "Architecture", "design": "Design",
    "data": "Data", "dataset": "Data", "experiment": "Experiments",
    "contribution": "Contribution", "result": "Findings", "finding": "Findings",
    "limitation": "Limitations", "weakness": "Limitations", "future work": "Future work",
}
PREFIX = "Compare the selected research."


def topic_list(text):
    """Split only a list of study facets. Preserve unknown qualifiers and named entities."""
    parts = re.split(r"\s*(?:,|\band\b|&)\s*", text.casefold().strip(" ?."))
    labels = []
    for part in parts:
        part = re.sub(r"\b(what|are|is|compare|contrast|summari[sz]e|explain|describe|identify|list|the|its|their|main|key|of|in|both|each|these|this|selected|studies|papers?|research|study|please)\b"," ",part)
        part = " ".join(part.split())
        if not part:
            continue
        topic = TOPICS.get(part) or TOPICS.get(part.removesuffix("s"))
        if not topic:
            return []
        labels.append(topic)
    return list(dict.fromkeys(labels))


def decompose(question, compare=False):
    body = question.removeprefix(PREFIX).strip() if compare else question.strip()
    if not body or (compare and re.fullmatch(
            r"(?i)(?:(?:compare|contrast|the|these|both|selected|two|papers?|studies|what|are|similarities|differences|and|between|their|main|key|how|do|they|differ)[ .?,]*)+", body)):
        return ["Objective", "Method", "Findings"] if compare else []
    parts = []
    for item in re.split(r"(?<=\?)\s*|\n+|;\s+|(?<=\.)\s+(?="+INTERROGATIVE+r"\b)",body,flags=re.I):
        item = re.sub(r"^\s*(?:(?:\d+[.)]|[-*•])\s*|and\s+)","",item,flags=re.I).strip()
        if not item:
            continue
        for clause in re.split(r"(?i)(?:,\s*|\s+)(?:and|also|as well as)\s+(?="+INTERROGATIVE+r"\b)",item):
            clause = clause.strip(" ,")
            labels = topic_list(clause)
            if labels and (compare or len(labels)>1):
                parts.extend(labels)
            elif clause:
                parts.append(clause)
    return list(dict.fromkeys(parts))


def per_paper(task):
    if task in TOPICS.values():
        return f"What is the main {task.lower()} of this study?" if task in ("Method","Objective","Contribution","Architecture","Design") else f"Describe the {task.lower()} of this study."
    return re.sub(r"(?i)\b(?:compare|contrast)\b","Describe",task)


def combine(result, jobs, compare):
    """Local traces retain local IDs. Display citations and checks use global IDs."""
    parts, texts, evidence, claims = [], [], [], []
    for label,paper,child in jobs:
        offset = len(evidence)
        refs = {e["ref"]:offset+i for i,e in enumerate(child["evidence"],1)}
        evidence.extend(dict(e,ref=refs[e["ref"]]) for e in child["evidence"])
        valid = child["outcome"]=="accepted" and child["citation_valid"]
        answer = child["answer"]
        if valid:
            answer = re.sub(r"\[(\d+)\]",lambda m:f"[{refs[int(m[1])]}]",answer)
            for c in child["claims"]:
                mapped = dict(c,supported_by=[refs[i] for i in c["supported_by"]],
                              checks=[dict(x,ref=refs[x["ref"]]) for x in c["checks"]])
                if c.get("replacement"):
                    x=c["replacement"]
                    mapped["replacement"]=dict(x,ref=refs[x["ref"]])
                claims.append(mapped)
        else:
            answer = "Processing error" if child["outcome"]=="error" else "No verified answer"
        parts.append(dict(label=label,paper=paper,answer=answer,ok=bool(valid),trace=child))
        texts.append(" · ".join(x for x in (label,paper) if x)+"\n"+answer)
    count=sum(p["ok"] for p in parts)
    errors=sum(p["trace"]["outcome"]=="error" for p in parts)
    outcome = ("accepted" if count==len(parts) else "partial" if count else
               "error" if errors else "abstained")
    result.update(outcome=outcome,parts=parts,comparison=compare,answer="\n\n".join(texts),
                  citation_valid=True if count else None,evidence=evidence,claims=claims,
                  revisions=sum(p["trace"]["revisions"] for p in parts))
    if compare:
        result["contrasts"]=contrasts(parts)
        result["answer"]+="\n"+"\n".join(result["contrasts"])
    return f"{count} of {len(parts)} parts supported. {errors} processing errors."


def contrasts(parts):
    """Report shared phrases only when they occur in the cited excerpts from every paper."""
    lines = []
    for label in dict.fromkeys(p["label"] for p in parts):
        group = [p for p in parts if p["label"]==label]
        if not all(p["ok"] for p in group):
            lines.append(f"{label} · No complete comparison. Check the missing cells.")
            continue
        by_source = []
        for p in group:
            phrases = {}
            for sentence in re.split(r"(?<=[.!?])\s+|\n",p["answer"]):
                refs = re.findall(r"\[\d+\]",sentence)
                if not refs:
                    continue
                words = re.findall(r"[\w-]+",re.sub(r"\[\d+\]","",sentence).lower())
                for n in range(2,6):
                    for start in range(len(words)-n+1):
                        span = words[start:start+n]
                        if len(terms(" ".join(span)))<2 or min(map(len,span))<3:
                            continue
                        if set(span)&{"the","and","for","are","our","was","this","which","using","that","with","from","study","paper","these","their","results","propose","show","present","used","were","introduce"}:
                            continue
                        phrases[" ".join(span)]=refs
            by_source.append(phrases)
        shared=set.intersection(*(set(d) for d in by_source))
        if shared:
            phrase=max(shared,key=lambda x:(len(x.split()),len(x),x))
            ids=" ".join(dict.fromkeys(r for d in by_source for r in d[phrase]))
            lines.append(f"{label} · The papers explicitly discuss “{phrase}” {ids}.")
        else:
            lines.append(f"{label} · No shared phrase established. The papers may still be related.")
        # Preserve each claim with its own attribution. Do not infer opposing results.
        cited = []
        for p in group:
            first = re.split(r"(?<=[.!?])\s+|\n",p["answer"])[0]
            if re.search(r"\[\d+\]",first):
                cited.append(f"{p['paper']} — {first}")
        if len(cited)==len(group) and len(set(re.sub(r"\[\d+\]","",p["answer"]) for p in group))>1:
            lines.append(label+" · Paper-specific evidence\n"+"\n".join(cited))
    return lines


def suggestions(library,names):
    """Suggest actual section headings and recurring subjects in the selected documents."""
    from collections import Counter
    phrases=Counter()
    sections=[]
    for name in names:
        chunks=library[name][0]
        for c in chunks:
            title=re.sub(r"^[\d.]+\s*","",c.section).strip()
            if 5<=len(title)<=45 and title not in sections and not re.search(r"(?i)references|bibliography|contents|@|https",title):
                sections.append(title)
        for c in chunks[:15]:
            phrases.update(sorted({w for w in terms(c.text) if len(w)>5 and w not in
                {"abstract","authors","introduction","results","figure","section","between","different","these","their","during","through"}}))
    for word,count in phrases.most_common(10):
        if count>=2:
            yield word.capitalize(),f"What does the research report about {word}?"
            break
    # Prefer informative, multi-word headings over front matter.
    sections.sort(key=lambda t: (len(t.split())<2, t.lower() in {"abstract","introduction"}))
    for title in sections:
        if title.isupper() and len(title)>8:
            title=title.capitalize()
        yield title,f"What does the {title} section explain?"
    for word,count in phrases.most_common(5)[1:]:
        yield word.capitalize(),f"How is {word} used in the paper?"
