import os
import re
from pathlib import Path
from collections import Counter
from answer_fit import boost
from signals import evidence_score, stems
import math
import faiss
import numpy as np


def encoder():
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("models/minilm", device="cpu", local_files_only=True)


def vectors(model, texts):
    return np.ascontiguousarray(model.encode(texts, batch_size=8,
                                normalize_embeddings=True), dtype="float32")


def terms(text):
    stop = set("and are for how what does the this that these those which from with they their paper selected research compare".split())
    return {w for w in re.findall(r"\w{3,}", text.lower()) if w not in stop}


def build(model, chunks):
    matrix = vectors(model, [c.text for c in chunks])
    return from_vectors(chunks,matrix)


def from_vectors(chunks,matrix):
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    object.__setattr__(index, "words", [terms(c.text) for c in chunks])
    object.__setattr__(index, "df", Counter(w for words in index.words for w in words))
    return chunks, index


def focus(question, name, chunks, compare):
    # Map acronyms to the paper that actually introduces them, even for numeric filenames.
    subject = Path(name).stem
    if compare:
        acronyms = re.findall(r"\b[A-Z]{2,}\b", question)
        intro = " ".join(c.text for c in chunks[:6])
        if acronyms:
            topic = max(acronyms, key=lambda a: intro.count(a) + 10 * (a in subject))
            if topic in intro or topic in subject:
                subject = topic
                for other in set(acronyms) - {topic}:
                    question = re.sub(r"\b" + other + r"\b", "", question)
        question = re.sub(r"(?i)compare (the selected research\. )?", "", question)
        question = f"{subject} {question}"
    return question


def rank(index, chunks, query, phrase, previous):
    scores, ids = index.search(query, len(chunks))
    words = terms(phrase)
    weights = {w: math.log(1 + len(chunks)/(1 + index.df[w])) for w in words}
    total = sum(weights.values()) or 1
    method = re.search(r"(?i)\b(how|method|methodology|approach|algorithm)\b", phrase)
    subject = stems(phrase)
    ranked = []
    for score, i in zip(scores[0], ids[0]):
        chunk = chunks[i]
        lexical = sum(weights[w] for w in sorted(words & index.words[i])) / total
        value = float(score) + 0.30 * lexical
        value += boost(phrase,chunk.text,chunk.page==1)
        value += evidence_score(subject,chunk,phrase)
        section = chunk.section.lower()
        if method:
            if re.search("experiment|evaluation|result|conclusion|assessment", section):
                value -= .18
            if re.search("method|procedure|algorithm|abstract|design|approach", section):
                value += .08
            if re.search(r"(?i)we propose|we introduce|we develop|we design|consists of|our approach", chunk.text):
                value += .09
        if re.search(r"(?i)limitation|drawback", phrase) and re.search(r"(?i)limitation|drawback|however|cannot", chunk.text):
            value += .12
        if "references" in section or len(chunk.text) < 70:
            value -= .15
        if chunk.id in previous:
            value -= .10
        ranked.append((value, chunk, float(score), index.words[i]))
    return sorted(ranked, key=lambda row: -row[0])


def task_priority(row):
    """For task comparisons, favour abstract passages describing applications."""
    value, chunk, _, _ = row
    if chunk.page != 1 and "abstract" not in chunk.section.lower():
        return value
    if re.search(r"(?i)@|https?://",chunk.text):
        return value - .15
    # Prefer demonstrated applications to author lists or related work.
    if re.search(r"(?i)\b(tasks?|challenge|demonstrate|applied to|application|designed to|aims? to)\b",chunk.text):
        return value + .55
    return value + .05


def retrieve(model, library, names, question, k, compare=False, previous=()):
    if not names:
        return []
    phrases = [focus(question, n, library[n][0], compare) for n in names]
    distinct = list(dict.fromkeys(phrases))
    queries = dict(zip(distinct, vectors(model, distinct)))
    groups = []
    for name, phrase in zip(names, phrases):
        chunks, index = library[name]
        seen = {e["chunk"] for e in previous if e["source"] == name}
        ranked = rank(index, chunks, queries[phrase][None,:], phrase, seen)
        if compare and re.search(r"(?i)\b(tasks?|applications?|objectives?|goals?)\b", question):
            ranked.sort(key=task_priority, reverse=True)
        group = []
        for row in ranked:
            words = row[3]
            if any(len(words & old[3]) > .76 * max(1, len(words | old[3])) for old in group):
                continue
            group.append(row)
            if len(group) == k:
                break
        groups.append(group)
    if compare:
        # Every paper gets its best passage before any paper gets a second.
        order = [row for i in range(k) for row in sorted(
            [g[i] for g in groups if i < len(g)], key=lambda row: -row[0])]
    else:
        order = sorted(sum(groups, []), key=lambda row: -row[0])
    budget = max(k, len(names)) if compare else k
    return [(chunk, score) for _, chunk, score, _ in order[:budget]]
