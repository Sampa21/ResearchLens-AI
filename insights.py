"""Select author statements and propose follow-up questions separately."""
import json
import re
import requests
from retrieval import retrieve, terms

CUES = {
    "Problem and motivation": r"\b(?:to assess|to determine|to understand|challenge|problem|difficult|motivation|prior work|remains unclear|little is known|our goal)\b",
    "Contribution and novelty": r"\b(?:we (?:present|introduce|propose|report|develop|derive|demonstrate)|our (?:approach|method)|this (?:study|paper) (?:presents|proposes))\b",
    "Important findings": r"\b(?:we (?:find|show|infer|estimate|observe|obtain|achieve)|our (?:results|analysis|observations|measurements)|outperforms?|is estimated|achieves?|results (?:show|indicate))\b",
    "Author-reported limitations": r"\b(?:our (?:main )?limitations?|limitation of (?:our|this)|we (?:cannot|were unable|are unable)|uncertainty in our|our .{0,45}(?:limited by|cannot|struggles)|struggles with|makes more .{1,30} errors|major source of uncertainty)\b",
}


def insight_rows(embed,library,name,overview,evidence,focus):
    chunks,_ = library[name]
    preferred = {e["chunk"] for e in evidence}
    candidates = {}
    for topic,cue in CUES.items():
        hits = retrieve(embed,library,[name],topic+" "+focus[:80],10,False)
        scores = {c.id:score for c,score in hits}
        pool = []
        for c in chunks:
            if re.search(r"references|bibliography|acknowledg",c.section,re.I):
                continue
            body = c.text.removeprefix(c.section).strip()
            for sentence in re.split(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+(?=[A-Z])",body):
                if not re.fullmatch(r"[A-Z][^@\[\]]{36,345}\.",sentence):
                    continue
                if re.search(r"et al\.|https?://|^(Figure|Table|See |It |This is )",sentence):
                    continue
                if not re.search(cue,sentence,re.I):
                    continue
                central = c.section.lower()=="abstract" or c.page==1 or "conclusion" in c.section.lower()
                value = scores.get(c.id,0) + .7*central + .15*(c.id in preferred)
                if topic=="Important findings" and re.search(r"\d",sentence):
                    value+=.45
                if topic=="Contribution and novelty" and re.match(r"(?:Here )?we (present|introduce|propose|report|develop|derive|demonstrate)\b",sentence,re.I):
                    value+=.65
                if topic=="Important findings" and re.search(r"\bwe (find|show|infer|estimate|observe|obtain|achieve)\b",sentence,re.I):
                    value+=.5
                pool.append((value,c,sentence,scores.get(c.id)))
        candidates[topic]=sorted(pool,key=lambda x:-x[0])
    rows,sources,used=[],[],set()
    for topic,pool in candidates.items():
        for _,c,line,score in pool:
            if line in used or line not in c.text:
                continue
            used.add(line)
            ref=len(sources)+1
            sources.append(dict(ref=ref,source=name,chunk=c.id,page=c.page,section=c.section,
                                original=c.text,text=line,similarity=score))
            rows.append(dict(topic=topic,text=line,ref=ref))
            break
        else:
            rows.append(dict(topic=topic,text="No explicit supporting statement found.",ref=None))
    return rows,sources


def questions(result,call):
    sources=result["evidence"]
    # Anchor both questions to one finding or limitation. The model never assigns citations.
    refs = {row["topic"]: row["ref"] for row in result["summary"]}
    ref = refs.get("Important findings") or refs.get("Author-reported limitations")
    if not ref:
        return []
    source = sources[ref-1]
    prompt = json.dumps({"excerpt":source["text"]},ensure_ascii=False)
    try:
        data=json.loads(call(result["model"],result["context"],prompt,insights=True))
        items=[]
        for label,key in [("Possible research gap","gap"),("Future research direction","direction")]:
            q=data[key].strip()
            if not re.fullmatch(r"(?:How|What|Would|Could|Can|Does|Do|Which|Under|Is|Are|To what)\b[^?!\[\]\n]{18,220}\?",q):
                continue
            if len(terms(q)&terms(source["text"]))<2 or set(re.findall(r"\d+",q))-set(re.findall(r"\d+",source["text"])):
                continue
            items.append(dict(label=label,text=q,ref=ref,page=source["page"]))
        return items
    except (ValueError,KeyError,TypeError,AttributeError,requests.RequestException,OSError,RuntimeError):
        return []
