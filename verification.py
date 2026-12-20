"""Small CPU evidence checks. The scores are model signals, never correctness probabilities."""
from functools import lru_cache
from pathlib import Path
import re
import json

ROOT = Path(__file__).resolve().parent
CUTS = json.loads((ROOT / "thresholds.json").read_text()) if (ROOT / "thresholds.json").exists() else {}
STOP = set("what who where when why which how does did about list cite give tell their they those this these from with were used your exact paper papers research study selected answer compare method methods into that and the for are was has have its".split())


def keywords(text):
    return {t.rstrip("s") for t in re.findall(r"\w{3,}", text.lower()) if t not in STOP}


def strength(question, text, cosine):
    words = keywords(question)
    fraction = len(words & keywords(text)) / max(1, len(words))
    return round(.65 * max(0, cosine) + .35 * fraction, 5)


@lru_cache(maxsize=1)
def classifier():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path = ROOT / "models/nli"
    if not (path/"model.safetensors").exists():
        raise ValueError("Claim checker missing. Run setup.ps1 to install the local model.")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True).eval()
    assert net.config.id2label[1].lower() == "entailment"
    return tokenizer, net


def infer(pairs):
    """Each hypothesis is tested against exactly one cited premise."""
    import torch
    tokenizer, net = classifier()
    values = []
    with torch.inference_mode():
        for offset in range(0, len(pairs), 4):
            premises, claims = zip(*pairs[offset:offset+4])
            inputs = tokenizer(list(premises), list(claims), return_tensors="pt",
                               padding=True, truncation=True, max_length=480)
            values.extend(net(**inputs).logits.softmax(-1).tolist())
    return values


def split_claims(answer):
    # Short independent sentences are requested. Split explicit compound clauses too.
    for sentence in re.split(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+(?=[A-Z0-9])|\n+", answer.strip()):
        refs = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", sentence)))
        for clause in re.split(r";\s+|,\s+(?:whereas|while|but)\s+|\s+and\s+(?=[A-Z][\w-]*\s+(?:is|was|has|uses|does|can)\b)", sentence):
            body = re.sub(r"\s*\[\d+\]", "", clause).strip(" .-*")
            if body:
                own = [int(n) for n in re.findall(r"\[(\d+)\]", clause)]
                yield body, list(dict.fromkeys(own or refs))


def numbers(text):
    return set(re.findall(r"(?<!\w)\d+(?:\.\d+)?", text.replace(",", "")))



def scientific_literals(text):
    """Bind each signed coefficient to its exponent and unit, never to nearby numbers."""
    normalized = text.replace("−","-").replace("–","-")
    pattern = (r"(?<![\w.])([+-]?\d+(?:\.\d+)?)"
               r"(?:[eE]([+-]?\d+)|\s*[×x*]\s*10\s*(?:\^\s*)?([+-]?\d+))"
               r"\s*(%|[A-Za-zµμ]+(?:/[A-Za-zµμ]+)*)?")
    for m in re.finditer(pattern,normalized):
        coefficient, exp, power, unit = m.groups()
        yield coefficient, exp or power, unit


def citation_conflict(claim, passage):
    """Veto literal conflicts before probabilistic entailment. No invented unit conversions."""
    from signals import expansion
    marker = expansion(claim)
    if marker:
        definition = re.findall(r"\w+", claim[marker.end():].lower())
        source = " ".join(re.findall(r"\w+", passage.lower()))
        if not definition or " ".join(definition) not in source:
            return "expansion absent"
    # Units, percentages and signs must be present with the actual value.
    def literals(text):
        text = text.replace("−","-").replace("–","-")
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        return re.findall(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(%|[a-zA-Zµμ]{1,6}\b)?", text)
    # A correct pair cannot be assembled from unrelated numbers elsewhere on the page.
    def relations(text):
        text = text.replace("−","-").replace("≤","<=").replace("≥",">=")
        return set(re.findall(r"([+-]?\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)|([<>]=?)\s*([+-]?\d+(?:\.\d+)?)",text))
    if relations(claim) - relations(passage):
        return "bound or uncertainty mismatch"
    scales = set(scientific_literals(passage))
    for coefficient, exponent, suffix in scientific_literals(claim):
        if not any(c == coefficient and x == exponent and (not suffix or suffix == unit)
                   for c,x,unit in scales):
            return "scientific quantity mismatch"
    present = literals(passage)
    for value,unit in literals(claim):
        if not any(number==value for number,_ in present):
            return "signed quantity absent"
        if unit=="%" or unit in {"s","ms","kg","g","mg","mm","cm","m","km","h","Hz","MHz","GHz","K","W","kW","mL","L"}:
            if (value,unit) not in present:
                return "unit mismatch"
    return ""


def check_claims(answer, evidence, predict=infer):
    items, pending, pairs = [], [], []
    for claim, refs in split_claims(answer):
        row = dict(claim=claim, checks=[], supported_by=[])
        items.append(row)
        for ref in refs:
            if not 1 <= ref <= len(evidence):
                continue
            passage = evidence[ref-1]["text"]
            check = dict(ref=ref, verdict="unknown")
            row["checks"].append(check)
            sentences = re.split(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+",passage)
            if any(claim.casefold() == s.strip(" .").casefold() for s in sentences):
                check["verdict"] = "exact"
            elif numbers(claim) - numbers(passage):
                check["verdict"] = "number absent"
            elif conflict := citation_conflict(claim, passage):
                check["verdict"] = conflict
            else:
                pending.append(check)
                pairs.append((passage, claim))
    if pairs:
        for check, (against, support, neutral) in zip(pending, predict(pairs), strict=True):
            check["entailment_signal"] = round(support, 4)
            if support >= CUTS["claim"] and support > max(against, neutral):
                check["verdict"] = "supported"
            else:
                check["verdict"] = "contradiction" if against > max(neutral, support) else "unclear"
    for row in items:
        row["supported_by"] = [c["ref"] for c in row["checks"] if c["verdict"] in ("supported", "exact")]
    return items


def render_supported(rows):
    return " ".join(r["claim"] + " " + " ".join(f"[{ref}]" for ref in r["supported_by"]) + "."
                    for r in rows if r["supported_by"])

def best_quote(claim, passage):
    """Find a complete, original sentence to show IN PLACE of an uncertain paraphrase."""
    words = keywords(claim)
    choices = []
    for text in re.split(r"(?<!Fig\.)(?<!Eq\.)(?<=[.!?])\s+",passage):
        if not (25 <= len(text) <= 400) or text[-1] not in ".!?" or not text[0].isupper():
            continue
        if re.search(r"\[\d+\]|https?://|@",text) or numbers(claim) - numbers(text):
            continue
        shared = words & keywords(text)
        if len(shared) >= 2:
            choices.append((len(shared)/len(words),text))
    return max(choices,default=(0,""))


def quote_instead(rows, evidence):
    """Never relabel a weak claim as supported. Replace it only with source words."""
    answers = []
    for row in rows:
        if row["supported_by"]:
            answers.append(render_supported([row]))
            continue
        matches = []
        for check in row["checks"]:
            if check["verdict"] != "unclear":
                continue
            ref = check["ref"]
            score, text = best_quote(row["claim"], evidence[ref-1]["text"])
            if score >= CUTS["quote"]:
                matches.append((score,text,ref))
        if not matches:
            return ""
        _,text,ref = max(matches)
        row["replacement"] = dict(text=text,ref=ref)
        answers.append(f"{text[:-1]} [{ref}].")
    return " ".join(dict.fromkeys(answers))
