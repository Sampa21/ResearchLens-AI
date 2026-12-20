"""Two-level extractive map/reduce for papers of arbitrary length, on CPU."""
from collections import defaultdict
import re
from retrieval import vectors, terms

# Semantic headings guide ranking. Explicit cues are required to avoid treating e.g.
# a result as a stated limitation just because it is the nearest available sentence.
FACETS = {
    "Objective": ("main goal purpose research problem motivation", r"\b(we (?:aim|study|investigate|propose|present|question|introduce|address|explore|review|have selected)|objective|aims? to|goal|purpose|this (?:study|paper|work))\b"),
    "Method": ("proposed method design procedure algorithm how it works", r"\b(method|approach|algorithm|architecture|procedure|baseline|we (?:used?|apply|train|introduce|propose|develop|employ)|consists of)\b"),
    "Data": ("datasets samples participants collected data evaluation corpus", r"\b(data ?sets?|corpus|corpora|benchmarks?|participants|samples?|subjects|observations|training data|records|data from)\b"),
    "Findings": ("experimental results main findings performance outcome improvement", r"\b(results? (?:show|indicate|demonstrate)|outperforms?|improves?|achieves?|achieved|showed that|we (?:found|find|show|observed|achieve)|reduced|higher than|significant(?:ly)?|better than)\b"),
    "Limitations": ("limitations failure cases weaknesses constraints", r"\b(limitations?|limited (?:by|to)|drawbacks?|weakness|caveat|fails? to|cannot|remains? (?:difficult|unclear)|loss of|information loss)\b"),
    "Future work": ("planned research next steps future work", r"\b(future (?:work|research|directions?|studies)|in the future|we (?:plan|intend|hope) to|further work|remains to be|next steps?|should (?:explore|investigate))\b"),
}


def outline(embed, chunks, focus="", detailed=False):
    """Map every section to its best sentences. Reduce across sections per facet."""
    facets = dict(FACETS)
    if detailed:
        facets.update({
            "Architecture": ("system components architecture layer design and connections",
                             r"\b(architecture|layers?|components?|consists of|composed of)\b"),
            "Experiments": ("empirical experiments evaluation comparison baseline protocol",
                            r"\b(we (?:evaluat(?:e|ed)|compar(?:e|ed)|test(?:ed)?|measur(?:e|ed)|conduct(?:ed)?)|experiments? (?:on|with|show)|evaluated (?:on|the|using))\b")})
    has_design = detailed and any(re.search(r"(?i)\b(architecture|architectural|system design)\b",c.text) for c in chunks)
    groups = defaultdict(dict)
    for chunk in chunks:
        if re.search(r"references|bibliography", chunk.section, re.I):
            continue
        key = chunk.section or f"Page {chunk.page or 1}"
        for text in re.split(r"(?<=[.!?])\s+(?=[A-Z])", chunk.text):
            if detailed:
                if chunk.section and text.startswith(chunk.section+" "):
                    text=text[len(chunk.section):].strip()
                text=text.lstrip("• ")
                if re.search(r"(?i)^(?:see |figure |table |as shown in |this work (?:is|was) supported)|\b(?:acknowledg(?:e)?ments?|funded by|supported by .*grant|we hope to report)\b",text):
                    continue
            text = re.sub(r"^(?:abstract|introduction|conclusion)\.?\s+", "", text, flags=re.I)
            if not (36 <= len(text) <= 420) or not re.match(r"[A-Z]", text):
                continue
            if not re.search(r"[.!?]$", text) or "http" in text or "@" in text:
                continue
            # A cited prior study is poor evidence for this paper's own fields.
            if re.search(r"(?i)\bet al\.\s*\(?(?:19|20)\d\d",text) and not re.search(r"(?i)\b(we|our)\b",text):
                continue
            if any(re.search(rx, text, re.I) for _,rx in facets.values()):
                groups[key].setdefault(text, chunk)
    labels = list(facets)
    queries = vectors(embed, [v[0] + " " + focus[:100] for v in facets.values()])
    # Encode only candidate sentences and discard their vectors after each batch.
    best = {}
    pending = [(group, text, chunk) for group, data in groups.items() for text,chunk in data.items()]
    for offset in range(0,len(pending),64):
        batch = pending[offset:offset+64]
        scores = vectors(embed,[item[1] for item in batch]) @ queries.T
        for (group, text, chunk), row in zip(batch,scores):
            for label, sim in zip(labels,row):
                if not re.search(facets[label][1], text, re.I):
                    continue
                # A proposal about future work cannot describe the current design.
                future = re.search(FACETS["Future work"][1], text, re.I)
                if future and label != "Future work":
                    continue
                if label == "Future work" and re.search(r"(?i)benefit future|inspire future",text):
                    continue
                if detailed:
                    if re.search(r"\[\d+|https?://|^(?:this|it|these|that)\s+(?:achieves?|is|was|shows?|suggests?)\b", text,re.I):
                        continue
                    if label=="Data" and not re.search(r"(?i)\b(dataset[s]?|data sets?|corpus|participants|subjects|sample[s]?|records|data from|observations of)\b", text):
                        continue
                    if label=="Architecture" and (not has_design or not re.search(r"(?i)\b(layers?|components?|architecture)\b",text)):
                        continue
                    if label=="Objective" and not re.search(r"(?i)\b(we|aim|objective|purpose|goal|this (paper|study))\b",text):
                        continue
                    # A standalone result must identify its subject. A demonstrative
                    # may refer to a baseline in a preceding sentence.
                    if label=="Findings" and re.search(r"(?i)\b(this|that|these|those) (technique|approach|method|model|algorithm|system)s?\b",text) and not re.search(r"(?i)\b(we|our)\b",text):
                        continue
                    # A hope expressed about this study may describe its current aim.
                    if label=="Future work" and re.search(r"(?i)\bwe hope to\b",text) and not re.search(r"(?i)\b(future|next|subsequent|further work)\b",text):
                        continue
                    if label=="Future work" and re.search(r"(?i)\b(this|that|these|those)\b",text) and len(text.split())<14:
                        continue
                value = float(sim)
                if detailed and label=="Findings" and re.search(r"(?i)\b(we|our)\b",text) and re.search("abstract|conclusion",group,re.I):
                    value += .55
                if detailed and label=="Data" and re.search(r"(?i)\bwe (?:collected|trained|evaluated|used|tested|sampled)\b",text):
                    value += .55
                if detailed and label=="Data" and re.search(r"(?i)\b(?:datasets|data sets|cohorts|samples)\b",text) and "," in text:
                    value += .35
                if detailed and label=="Architecture" and re.search(r"(?i)architectur|design",group):
                    value += .5
                if group.casefold() == "abstract" and label in ("Objective","Findings"):
                    value += .35
                # A summary should describe the study, not simply the nearest named subtask.
                if label == "Objective":
                    if re.search(r"(?i)our (?:main )?(?:goal|objective)|we (?:present|introduce|propose|investigate)",text):
                        value += .38
                    if re.search(r"(?i)outside the scope|task where|in (?:section|table|appendix)",text):
                        value -= .35
                if label == "Data" and re.search(r"(?i)\b(?:we|our)\b.{0,80}\b(?:use|train|evaluate|collect|test)\w*",text):
                    value += .23
                central = bool(re.search("abstract|conclusion",group,re.I)) or chunk.page==1
                if label=="Findings" and central and re.search(
                        r"(?i)results?\b.*\b(show|indicate)|outperform|we (found|observed)|our .{1,50}achieves?",text):
                    value += .42
                if label=="Future work":
                    if re.search(r"(?i)benefit future|for future research|this approach further|hope this",text):
                        continue
                    if re.search(r"(?i)we (?:advocate|plan to|intend to)|should (?:explore|investigate)",text):
                        value += .28
                if label=="Objective" and re.search(r"(?i)this line of|this approach|these problems",text):
                    value -= .25
                if label=="Data" and re.search(r"(?i)\b(evaluate|train|use|experiments?)\b",text):
                    value += .14
                if label == "Method" and re.search(r"(?i)we (?:introduce|propose|develop|design)|consists of",text):
                    value += .32
                if label == "Findings" and re.search(r"(?i)results? (?:show|indicate)|outperform|achieves?|we found",text):
                    value += .26
                if label == "Objective" and re.search(r"(?i)aim|goal|we (?:question|investigate|study|address)",text):
                    value += .2
                if label == "Future work" and re.search(r"(?i)we (?:plan|intend|advocate)|should",text):
                    value += .2
                if terms(group) & terms(facets[label][0]):
                    value += .14
                if "abstract" in group.lower() or chunk.page == 1:
                    value += .24 if label in ("Objective","Data") else .08
                if label in ("Data", "Findings") and re.search(r"\d", text):
                    value += .08
                if label in ("Method","Objective") and "we " in text.lower():
                    value += .08
                # A sentence might already be used for a different heading.
                choices = best.setdefault((group,label),[])
                choices.append((value,chunk,text,float(sim)))
                choices.sort(key=lambda item:-item[0])
                del choices[3:]
    evidence, overview, used = [], [], set()
    for label in ["Findings","Method","Objective","Data","Limitations","Future work"] + (["Architecture","Experiments"] if detailed else []):
        ranked = sorted((entry for (_,topic),items in best.items() if topic==label for entry in items),
                        key=lambda x:-x[0])
        choices = [item for item in ranked if item[2] not in used]
        if detailed and label=="Objective" and not choices:
            # A single introductory sentence can describe both goal and method.
            choices = [item for item in ranked if item[1].section.lower()=="abstract"]
        if not choices:
            overview.append(dict(topic=label, text="No clear supporting passage found.", ref=None))
            continue
        _,chunk,text,sim = choices[0]
        used.add(text)
        ref = len(evidence)+1
        evidence.append(dict(ref=ref,source=chunk.source,page=chunk.page,section=chunk.section,
                             text=text,original=chunk.text,chunk=chunk.id,similarity=sim))
        overview.append(dict(topic=label,text=text,ref=ref))
    if detailed:
        labels=["Objective","Method","Architecture","Data","Experiments","Findings","Limitations","Future work"]
    overview.sort(key=lambda r: labels.index(r["topic"]))
    return overview, evidence, dict(chunks_scanned=len(chunks), sections_with_candidates=len(groups),
                                    section_candidates=len(best), sentences=len(pending))



def synopsis_sources(chunks, rows, evidence, context):
    """Prefer a contiguous author overview, then fill gaps from the section scan."""
    pool = []
    seen = set()
    budget = min(3000,2*(context-1000))
    for c in chunks:
        if c.page and c.page>3:
            break
        if c.section.lower()!="abstract" and not c.text.lower().startswith("abstract"):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", c.text):
            sentence = re.sub(r"(?i)^abstract[.:\s]+","",sentence)
            if not 38<=len(sentence)<=425 or not sentence.endswith(".") or not sentence[0].isupper():
                continue
            if re.search(r"@|https?://|\[\d|et al\.",sentence):
                continue
            if sentence not in seen and len(sentence)<=budget:
                seen.add(sentence)
                pool.append(dict(ref=len(pool)+1,source=c.source,page=c.page,section=c.section,
                                 chunk=c.id,text=sentence,original=c.text,similarity=None))
                budget-=len(sentence)
        if len(pool)>=6:
            break
    for row in rows:
        if row["ref"] and row["text"] not in seen and len(row["text"])<=budget:
            pool.append(dict(evidence[row["ref"]-1],ref=len(pool)+1))
            seen.add(row["text"])
            budget-=len(row["text"])
    return pool
