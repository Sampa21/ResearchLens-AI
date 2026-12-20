"""Small lexical signals shared by retrieval and answer checks."""
import re

# Keep inflections close without erasing technical strings or negations.
STOP = set("the and what which was were did does these this for from how with who that their about have are been our two many between they paper selected research compare both study reported when would".split())


def stems(text):
    words = re.findall(r"\w{3,}", text.lower())
    return {re.sub(r"(?<=\w{4})(?:ing|ed|s)$", "", w) for w in words if w not in STOP}


def sentences(text):
    return re.split(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+(?=[A-Z0-9])",text)


def expansion(text):
    return re.search(r"(?i)\b(?:stands? for|short for|abbreviat(?:ion|ed) (?:of|as)|acronym for)\b",text)


def evidence_score(subject, chunk, query):
    """Reward terms that occur together. Prefer the abstract over a passing mention."""
    if not subject:
        return 0
    lines = sentences(chunk.text)
    overlap = max(len(stems(s) & subject) for s in lines) / len(subject)
    abstract = "abstract" in chunk.section.lower() or chunk.text.lower().startswith("abstract")
    value = .24*overlap + .13*abstract + .06*(chunk.page==1)
    if expansion(query) and expansion(chunk.text) and overlap:
        value += .45
    if re.search(r"\b(doi:|arxiv:)|@|https?://",chunk.text,re.I):
        value -= .12
    if units(query) and any(unit_match(query,line) for line in lines):
        value += .45
    return value

# Canonical spellings only. No implicit conversions between inverse quantities.
UNITS = {
    "percent": r"%|\bpercent(?:age)?\b",
    "km/h": r"\bkilomet(?:er|re)s? per hour\b|km/h\b",
    "rpm": r"\brevolutions? per minute\b|rpm\b",
    "fps": r"\bframes? per second\b|\bframe rate\b|fps\b",
    "Hz": r"\bhertz\b|hz\b",
    "ms": r"\bmilliseconds?\b|ms\b",
    "kg": r"\bkilograms?\b|kg\b",
}


def units(text):
    return {key for key,pattern in UNITS.items() if re.search(r'(?<![a-z])(?:'+pattern+r')',text,re.I)}


def unit_match(question, sentence):
    requested = units(question)
    if not requested or not requested <= units(sentence):
        return False
    subject = question
    for key in requested:
        subject = re.sub(r"(?<![a-z])(?:"+UNITS[key]+")"," ",subject,flags=re.I)
    topic = stems(subject)-{"run","achieve","report","per","rate","measur","value"}
    if not topic or not topic <= stems(sentence):
        return False
    return all(re.search(r"\d\s*(?:"+UNITS[key]+r")",sentence,re.I) for key in requested)
