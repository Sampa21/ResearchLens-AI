from comparison import comparison_plan
from tests.test_core import embed
from document_processor import process
from retrieval import build
from answer_fit import fit


def test_comparison_does_not_ignore_special_qualifiers():
    papers = {n:build(embed,process(n,b"Our goal is to measure rainfall on distant islands.")) for n in ("a.txt","b.txt")}
    assert comparison_plan(embed,papers,list(papers),"Compare applications in radiology",3,2048,[]) is None


def test_reject_unrelated_fallback():
    assert fit("Which two cities hosted the meeting?", "The meeting was held in January and February.",True)
