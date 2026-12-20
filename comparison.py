"""Document-local evidence for comparison axes. No author or domain dictionaries."""
import re

from retrieval import retrieve, vectors, terms
from evidence import prepare, assess


# An axis needs a cue in the question AND an independent cue in the passage.
AXES = {
    "Application": (r"\b(tasks?|applications?|objectives?|goals?|purposes?|problems?)\b",
                    "main application task purpose objective experimental demonstration",
                    r"\b(task[s]?|designed to|allows? us to|demonstrate|applications?|challenge for|aim[s]? to|our goal|we (?:present|address|study|investigate))\b"),
    "Method": (r"\b(methods?|methodolog\w*|approach\w*|algorithms?|mechanisms?)\b",
               "proposed method procedure algorithm model design how it works",
               r"\b(we (?:propose|introduce|present|develop|design|formulate|use)|consists of|by \w+ing|we (?:explicitly )?\w+.{1,45}\bas \w+ing|our (?:method|approach)|algorithm|mechanism)\b"),
    "Data": (r"\b(datasets?|data sets?|corpora|samples?)\b","datasets used for training and evaluation",
             r"\b(dataset[s]?|data set[s]?|corpus|samples?|participants)\b"),
    "Limitations": (r"\b(limitations?|weaknesses?|drawbacks?)\b","reported limitations and weaknesses",
                    r"\b(limitations?|limited by|cannot|fails? to|drawbacks?)\b"),
}


def axes_for(question):
    return [label for label,(cue,_,_) in AXES.items() if re.search(cue,question,re.I)]


def comparison_plan(embed, library, names, question, k, context, trace):
    axes = axes_for(question)
    if not axes or len(axes)*len(names)>max(4,context//480):
        return None
    # Do not silently drop specific qualifiers when reducing a request to broad axes.
    generic = set("contrast original study studies addressed address focus main differ differences systems both between goals proposed work across each their two research papers compare".split())
    remaining = question
    for axis in axes:
        remaining = re.sub(AXES[axis][0]," ",remaining,flags=re.I)
    anchors = terms(remaining)-generic
    if any(not any(word in library[n][1].df for n in names) for word in anchors):
        return None
    plan = []
    for axis in axes:
        _, intent, cue = AXES[axis]
        for name in names:
            chunks, _ = library[name]
            # Search one index at a time. Use the paper's own introduction for context.
            intro = next((c.text[:145] for c in chunks if "abstract" in c.text[:25].lower()),"")
            local = " ".join(sorted(w for w in anchors if w in library[name][1].df))
            query = " ".join([intent,local,intro])
            hits = retrieve(embed,library,[name],query,max(12,k))
            pool = {c.id:(c,s) for c,s in hits}
            # Give the abstract a chance even when semantic retrieval favours related work.
            vector = vectors(embed,[query])[0]
            for i,c in enumerate(chunks[:24]):
                if (c.page in (1,None) or "abstract" in c.section.lower()) and c.id not in pool:
                    pool[c.id]=(c,float(library[name][1].reconstruct(i) @ vector))
            candidates = []
            for c,sim in pool.values():
                if re.search("references|bibliography",c.section,re.I):
                    continue
                for line in re.split(r"(?<=[.!?])\s+(?=[A-Z])",c.text):
                    if not 42<=len(line)<=390 or not line.endswith(".") or not line[0].isupper():
                        continue
                    if not re.search(cue,line,re.I) or re.search(r"@|https?://|\[\d+",line):
                        continue
                    score = sim + .16*bool(terms(line)&anchors) + .18*bool(c.page==1 or "abstract" in c.section.lower())
                    score += .18*bool(re.search(r"\b(we|our|us)\b",line,re.I))
                    if axis=="Application":
                        # Separate the authors' contribution from background and speculative uses.
                        if re.search(r"(?i)typical use|potential applications|previous work|typically used",line):
                            continue
                        if re.search(r"(?i)we (show|demonstrate|present|apply)|us to demonstrate|our goal",line):
                            score += .55
                        score += .45*bool(re.search(r"demonstrate|challenge for|on .{0,50}tasks?\b|our goal|aims? to",line,re.I))
                        score -= .3*bool(re.search(r"other tasks|previous work|recent years|prior work",line,re.I))
                    if axis=="Method":
                        # Prefer a mechanism over a statement that a method exists.
                        if re.search(r"(?i)\b(by \w+ing|as \w+ing|using|via|consists of|through)\b",line):
                            score += .40
                        score += .26*bool(re.search(r"\b(by \w+ing|we (?:propose|introduce|develop)|consists of)",line,re.I))
                    candidates.append((score,c,sim,line))
            if not candidates:
                return None
            _,chunk,similarity,sentence = max(candidates,key=lambda row:row[0])
            plan.append((axis,chunk,similarity,sentence))
            trace.append(dict(stage="paper criterion",query=name+" / "+intent,
                              evidence=prepare(hits[:k],context)))
    if any(not any(word in terms(line) or word in terms(c.text) for _,c,_,line in plan)
           for word in anchors if len(word)>3 and word not in terms(" ".join(names))):
        return None
    evidence = prepare([(c,s) for _,c,s,_ in plan],context)
    for e,(axis,c,_,sentence) in zip(evidence,plan):
        e.update(criterion=axis,text=sentence)
    assess(evidence,question,names,True)
    return evidence


# Only unrestricted overview requests qualify. A date, subject or other
# qualifier must continue through normal retrieval.
def overview_topic(question):
    tokens = set(re.findall(r"\w+", question.casefold()))
    filler = set(("what which how is are was were does do did the a an this these each of "
                  "in by for its their both main key primary central overall major selected "
                  "paper papers study studies research authors author compare contrast "
                  "identify describe explain report reported address cover differ").split())
    focus = tokens - filler
    for topic, terms in {
        "Objective": "objective objectives goal goals purpose aim aims problem problems",
        "Scope": "review topics topic scope",
        "Findings": "results result finding findings outcome outcomes",
        "Contribution": "contributions contribution novelty",
        "Method": "method methods methodology approach",
    }.items():
        if focus and focus <= set(terms.split()) and focus != {"review"}:
            return topic
    return None


# Require the authors to explicitly describe their own work.
OPENING = {
    "Objective": r"\b(?:we (?:aim|seek|investigate|explore|study|examine|address|review|analy[sz]e|have selected|present)|our (?:aim|goal|objective)|this (?:paper|study) (?:examines|investigates|explores|reviews))\b",
    "Scope": r"\b(?:we (?:review|survey|cover)|this (?:review|survey) (?:covers|examines))\b",
    "Findings": r"\b(?:we (?:achieve|show|found|find|demonstrate|observed)|our results (?:show|indicate)|showed that)\b",
    "Contribution": r"\bwe (?:introduce|propose|develop|present)\b",
    "Method": r"\b(?:we (?:used?|appl(?:y|ied)|employ(?:ed)?|train(?:ed)?|conduct(?:ed)?)|our (?:method|approach) (?:uses|combines))\b",
}


def opening_plan(embed, library, names, question, context, trace):
    """Return one verbatim, attributed overview per paper or defer entirely."""
    topic = overview_topic(question)
    if not topic or not names or not all(name in library for name in names):
        return None
    hits, lines = [], []
    query = vectors(embed,[question])[0]
    for name in names:
        chunks, index = library[name]
        for i,chunk in enumerate(chunks):
            if chunk.page not in (1,2):
                continue
            abstract = chunk.section.strip().lower() == "abstract"
            if not abstract and (chunk.page != 1 or chunk.section or i >= 8):
                continue
            for line in re.split(r"(?<=[.!?])\s+(?=[A-Z])",chunk.text):
                line = re.sub(r"(?i)^abstract[.:\s]+","",line)
                if not (40 <= len(line) <= 405 and line[0].isupper() and line.endswith(".")):
                    continue
                if re.search(r"@|https?://|\[|\]|et al\.|(?i:previous work|future work)",line):
                    continue
                if re.search(OPENING[topic],line,re.I):
                    hits.append((chunk,float(index.reconstruct(i) @ query)))
                    lines.append(line)
                    break
            if hits and hits[-1][0].source == name:
                break
        if not hits or hits[-1][0].source != name:
            return None
    if sum(map(len,lines)) > (context-1100)*2:
        return None
    evidence = prepare(hits,context)
    for e,line in zip(evidence,lines,strict=True):
        e.update(text=line,criterion=topic)
    assess(evidence,question,names,len(names)>1)
    trace.append(dict(stage="Opening statements",query=question,evidence=evidence))
    return evidence
