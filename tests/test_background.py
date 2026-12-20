from comparison import comparison_plan
from tests.test_core import embed
from document_processor import process
from retrieval import build
from answer_fit import direct


def test_background_is_not_a_contribution():
    papers = {n:build(embed,process(n,b"The typical use is on satellite navigation tasks. We demonstrate a new technique for forest mapping tasks.")) for n in ("a.txt","b.txt")}
    plan=comparison_plan(embed,papers,list(papers),"Compare tasks",3,2048,[])
    assert all("forest mapping" in p["text"] for p in plan)


def test_definition_prefers_specific_attributes():
    ev=[dict(ref=1,text="We introduce a new model called ABC for tile repair.",similarity=.9),
        dict(ref=2,text="We introduce a two-stage neural model called ABC for tile repair.",similarity=.8)]
    assert "two-stage" in direct("What type of model is ABC?",ev)
