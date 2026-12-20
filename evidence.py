"""Assess evidence before asking Qwen to write. Search once more when uncertain."""
import re
from retrieval import retrieve
from verification import CUTS, strength, keywords


def prepare(hits, context):
    limit = min(480, (context-1100)*2 // max(1,len(hits)))
    return [dict(ref=i,source=c.source,page=c.page,chunk=c.id,section=c.section,
                 text=c.text[:limit], original=c.text, similarity=score)
            for i,(c,score) in enumerate(hits,1)]


def assess(evidence, question, names, compare):
    for e in evidence:
        e["signal"] = strength(question,e["text"],e["similarity"])
    if compare:
        return min((max((e["signal"] for e in evidence if e["source"]==n),default=0)
                    for n in names), default=0)
    return max((e["signal"] for e in evidence), default=0)


def search(embed, library, names, question, k, context, compare, previous, trace, status):
    query = question
    if previous and re.search(r"\b(that|this|those|its|their|they|it|these|them)\b", question, re.I):
        query += " " + previous[:120]
    status("Finding relevant passages")
    initial = retrieve(embed,library,names,query,k,compare)
    evidence = prepare(initial,context)
    value = assess(evidence, question, names, compare)
    trace.append(dict(stage="initial", query=query, score=value, evidence=evidence))
    if value < CUTS["evidence"]:
        status("Checking a wider selection of passages")
        alternate = " ".join(sorted(keywords(query))) or query
        wider = retrieve(embed,library,names,alternate,max(k*3,9),compare)
        # Rank the expanded pool against the original request, retaining paper coverage.
        pool = {(c.source,c.id):(c,s) for c,s in initial+wider}
        ranked = sorted(pool.values(), key=lambda p:-strength(question,p[0].text,p[1]))
        chosen = []
        if compare:
            for n in names:
                first = next((p for p in ranked if p[0].source==n),None)
                if first:
                    chosen.append(first)
        chosen.extend(p for p in ranked if p not in chosen)
        second = prepare(chosen[:max(k,len(names) if compare else 1)],context)
        score = assess(second,question,names,compare)
        trace.append(dict(stage="expanded",query=alternate,score=score,evidence=second))
        if score > value:
            evidence, value = second, score
    # Generic reading actions supply no topical keywords. Do not reject for low lexical overlap.
    broad = question.lower().startswith(("explain the methodology of this paper",
                                          "identify the main findings of this paper",
                                          "identify the limitations reported by the authors"))
    enough = bool(evidence) and (value >= CUTS["floor"] or broad or not keywords(question))
    trace[-1]["decision"] = "proceed" if enough else "insufficient"
    return evidence, enough
