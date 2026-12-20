from document_processor import process
from tests.test_core import embed
from summary import outline
from comparison import comparison_plan
from retrieval import build


def test_mechanism_over_description():
    docs = {n: build(embed,process(n,b"We present a promising new model in this work. We design a model by combining rainfall records and soil samples.")) for n in ("first.txt","second.txt")}
    result = comparison_plan(embed,docs,list(docs),"Compare the methods",3,2048,[])
    assert len(result)==2 and all("combining" in e["text"] for e in result)


def test_heading_alternative():
    text=b"Our goal is to investigate seasonal migration in coastal wetlands. The procedure consists of repeated sample collection and tagging. Results show that our method improves detection."
    rows,_,_=outline(embed,process("study.txt",text))
    values={r["topic"]:r["text"] for r in rows}
    assert "wetlands" in values["Objective"]
    assert "collection" in values["Method"]
    assert "improves" in values["Findings"]
