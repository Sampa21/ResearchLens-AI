import numpy as np
import pytest
from document_processor import Chunk
from comparison import opening_plan, overview_topic
from retrieval import build
from workflow import run, FAST, CHECK


class Embed:
    def encode(self,texts,**kwargs):
        return np.ones((len(texts),2),dtype=np.float32)/np.sqrt(2.0)


def library():
    m=Embed()
    return m,{name:build(m,[Chunk(name,1,"C1",text,"Abstract")]) for name,text in [
        ("one.pdf","We investigate the effect of soil moisture on plant growth."),
        ("two.pdf","We review recent advances in the study of housing policy."),
        ("none.pdf","Earlier work explored teaching methods and classroom design.")]}


@pytest.mark.parametrize("q",["What were the results in 2020?", "Which method was used for forecasting?",
                              "What is the primary aim for rural patients?", "What limitations did they report?",
                              "How do the objectives and methods differ?", "What was the budget?"])
def test_specific_question_keeps_normal_route(q):
    assert overview_topic(q) is None


def test_all_sources_required():
    m,lib=library()
    q="Compare the selected research. What is the purpose of each study?"
    assert not opening_plan(m,lib,["one.pdf","none.pdf"],q,2048,[])
    ev=opening_plan(m,lib,["one.pdf","two.pdf"],q,2048,[])
    assert [(e["ref"],e["page"],e["source"]) for e in ev]==[(1,1,"one.pdf"),(2,1,"two.pdf")]
    assert all(e["text"] in e["original"] for e in ev)


def test_overview_and_review_are_separate():
    m,lib=library()
    q="What is the purpose of the study?"
    quick=run(m,lib,["one.pdf"],q,FAST,"mock",call=lambda *args:"INSUFFICIENT")
    assert quick["outcome"]=="accepted" and "moisture" in quick["answer"]
    def reject(*args):
        if args[-1] is True:
            return '{"groundedness":5,"relevance":1,"completeness":1,"feedback":"Missing context"}'
        return "INSUFFICIENT"
    r=run(m,lib,["one.pdf"],q,CHECK,"mock",call=reject)
    assert r["reviews"] and r["outcome"]=="abstained"


def test_prior_study_does_not_supply_dataset():
    from summary import outline
    chunk=Chunk("one.pdf",2,"C1","Smith et al. (2013) evaluated these datasets using 400 participants.","Background")
    rows,ev,_=outline(Embed(),[chunk])
    assert not ev
