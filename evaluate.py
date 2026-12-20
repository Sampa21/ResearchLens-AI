"""Run with python evaluate.py --limit 3 for the paired smoke benchmark."""
import argparse
import json
from pathlib import Path
from document_processor import process
from retrieval import encoder, build
from workflow import FAST, CHECK, run
from llm import MODELS

LOG = Path("evaluation/results.jsonl")
# Question, required documents, manual reference
CASES = [
    ("How is F1 defined? Cite the source.", ["Metrics"], "Harmonic mean of precision and recall"),
    ("What was the exact training GPU serial number?", [], "Abstain"),
    ("Compare the data splits used in the forest experiment and malware detection.",
     ["Forests", "Detection"], "By patient versus chronological"),
    ("How does LIME explain a prediction?", ["Attribution"], "Proximity-weighted local surrogate"),
    ("What limits the malware study?", ["Detection"], "Packed files excluded"),
    ("Why split by patient?", ["Forests"], "Prevent leakage"),
    ("Contrast local and global explanations.", ["Explanations"], "One prediction versus overall patterns"),
    ("What is the SHAP baseline used for? Cite evidence.", ["Attribution"], "Reference for feature contributions"),
    ("Which error trade-off appeared in malware detection and what metric tracks missed cases?",
     ["Detection", "Metrics"], "Fewer misses but more false alarms. Recall"),
    ("What is the exact numerical accuracy of the forest?", [], "Abstain"),
    ("How did rankings vary across hospitals and LIME seeds?",
     ["Explanations", "Attribution"], "Both varied"),
    ("Who funded the hospital study?", [], "Abstain"),
]


def library_from_samples(embed):
    return {p.name: build(embed, process(p.name, p.read_bytes()))
            for p in sorted(Path("sample_data").glob("*.txt"))}


def record(result, expected, reference):
    found = {e["source"] for e in result["evidence"]}
    result.update(reference=reference, required=expected,
                  hit=set(expected) <= found if expected else None,
                  correct_abstention=result["outcome"] == "abstained" if not expected else None)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf8") as file:
        print(json.dumps(result), file=file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--limit", type=int, default=len(CASES))
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    args = parser.parse_args()
    embed = encoder()
    library = library_from_samples(embed)
    for question, sources, reference in CASES[args.skip:args.skip + args.limit]:
        expected = [s + ".txt" for s in sources]
        compare = len(expected) > 1
        for mode in [FAST, CHECK]:
            result = run(embed, library, expected if compare else list(library),
                         question, mode, args.model, compare=compare)
            record(result, expected, reference)
            print(question, mode, result["outcome"], result["seconds"], result["answer"], result["reason"], flush=True)
