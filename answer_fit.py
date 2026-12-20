"""Question fit is independent of entailment. Use narrow, auditable answer shapes."""
import re
from verification import keywords
from signals import expansion, stems, units, unit_match


def identifiers(text):
    return set(re.findall(r"\b[a-z]+\d{3,}\b",text.lower()))


def words(text):
    return keywords(text) - {"kind","type","role","form","play","help","two","many","long",
                             "change","proposed","score","address","task","contrast","original"}


def fit(question, text, fallback=False):
    """Reject missing subjects, unsupported requests for quantities and empty restatements."""
    terms = words(question)
    overlap = terms & keywords(text)
    if fallback and len(terms)>1 and len(overlap)/len(terms)<.55:
        return "Quotation lacks key question terms"
    if identifiers(question) - identifiers(text):
        return "Missing the requested identifier"
    if len(terms)>=2 and not overlap:
        return "No question subject in answer"
    if re.search(r"(?i)\b(how many|how long|what number|what percentage)\b",question):
        if not re.search(r"(?i)\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a second|half|dozen|hundred)\b", text):
            return "Missing quantity"
    if re.search(r"(?i)\b(which|what) two\b",question) and not re.search(r"(?i)\band\b|,|&",text):
        return "Missing a requested item"
    new_values = set(re.findall(r"\d+(?:\.\d+)?",text)) - set(re.findall(r"\d+(?:\.\d+)?",question))
    if len(terms)>2 and not (keywords(text)-keywords(question)) and not new_values:
        return "No new answer content"
    return ""


def kind(question):
    for label, pattern in [
        ("identifier",r"\b[a-z]+\d{3,}\b"),
        ("relationship",r"\broles?\b.*\band\b"),
        ("change",r"\b(change|changed|reduce|reduced|improve)\b"),
        ("definition",r"\b(kind|type|class|family) of\b"),
        ("count",r"\bhow many\b"),
        ("measurement",r"\b(score|rate|accuracy|ratio|percentage|error)\b"),
    ]:
        if re.search(pattern,question,re.I):
            return label
    return ""


def boost(question, text, first):
    """Weight explicit relationships above repeated topic words."""
    shape = kind(question)
    shared = words(question) & keywords(text)
    fraction = len(shared)/max(1,len(words(question)))
    if shape=="identifier" and identifiers(question) <= identifiers(text):
        return .45*fraction
    if shape=="relationship" and fraction>=.75 and re.search(r"\band\b",text,re.I):
        return .32 + .12*first
    if shape=="definition" and re.search(r"(?i)\b(named|called|we introduce|defined as|consists of)\b",text):
        return .30*fraction + .08*first
    return 0


def precise_statement(question, evidence):
    """Use an intact definition or measurement only with a complete subject match."""
    if not re.match(r"(?i)^(what|which|how many)\b", question):
        return ""
    subject = stems(question)-{"value","give","report","author","authors","many"}
    tags = set(re.findall(r"\b(?:[A-Z][A-Z0-9-]+s?|[A-Za-z]\d+)\b",question))
    for item in evidence:
        for line in re.split(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+(?=[A-Z])",item["text"]):
            if not line.endswith(".") or not line[0].isupper() or re.search(r"@|https?://|\[|et al\.",line):
                continue
            if not subject <= stems(line) or not all(tag in line for tag in tags) or fit(question,line):
                continue
            definition = (len(tags)==1 and re.search(r"(?i)\b(called|defined as|named|we introduce)\b",line)
                          and "("+next(iter(tags))+")" in line)
            measurement = len(subject)>=3 and re.search(r"(?:[<>≤≥=±]|[0-9]\s*%|\bof)\s*\d",line)
            if definition or measurement:
                return line[:-1]+f" [{item['ref']}]."
    return ""


def direct(question, evidence):
    """Prefer a whole source sentence when the requested slots co-occur in it."""
    precise = precise_statement(question,evidence)
    if precise:
        return precise
    shape = kind(question)
    if not shape and not units(question) and not expansion(question) and not re.search(r"(?i)^how (?:do|does|did) ",question):
        return ""
    terms = words(question)
    choices = []
    for e in evidence:
        lines = re.split(r"(?<=[.!?])\s+(?=[A-Z])",e["text"])
        for i,line in enumerate(lines):
            if shape=="change" and i:
                line = lines[i-1]+" "+line
            if not 30<=len(line)<=460 or not (line[0].isupper() or line[0].isdigit()) or not line.endswith("."):
                continue
            if re.search(r"@|https?://|\[\d+|et al\.",line) or fit(question,line):
                continue
            if unit_match(question,line):
                choices.append((1+e["similarity"],line,e["ref"]))
                continue
            # A definitional or mechanism question needs explicit wording in the sentence.
            if not shape:
                if expansion(question):
                    if expansion(line) and stems(question) <= stems(line):
                        choices.append((1+e["similarity"],line,e["ref"]))
                elif (len(stems(question))>=3 and stems(question)<=stems(line)
                      and re.search(r"(?i)\b(by \w+ing|using|through|via)\b",line)):
                    choices.append((1+e["similarity"],line,e["ref"]))
                continue
            fraction = len(terms & keywords(line))/max(1,len(terms))
            if fraction < .55 or len(terms & keywords(line))<2:
                continue
            patterns = {
                "identifier":r"\band\b|,",
                "relationship":r"\b(to|enables?|for)\b.+\band\b.+\b(to|enables?|for)\b",
                "definition":r"\b(named|called|we introduce|defined as|consists of)\b",
                "change":r"\b(from|is|was)\b.+\b(reduces?|increases?|decreases?|improves?)\b.+\bto\b",
                "count":r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
                "measurement":r"\d+[.]\d+|\bof \d+\b",
            }
            if not re.search(patterns[shape],line,re.I):
                continue
            if shape=="measurement" and not re.search(r"(?i)\b(score|rate|accuracy|ratio|percentage|error)\b",line):
                continue
            # Do not answer a query about another population, date or metric from a similar number.
            if shape in ("measurement","count") and fraction<.70:
                continue
            # A direct definition usually contains a descriptive compound before the noun.
            detail = .25 if shape=="definition" and re.search(r"\b[a-z]+-[a-z]+\s+[a-z]{3,}\s+[a-z]{3,}",line) else 0
            choices.append((fraction+detail+.1*e["similarity"],line,e["ref"]))
    if not choices:
        return ""
    _,line,ref=max(choices)
    return " ".join(s[:-1]+f" [{ref}]." for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])",line))
