import pytest
from requests_plan import decompose,combine,per_paper
from verification import citation_conflict
from answer_fit import precise_statement
from workflow import run, FAST, CHECK


def test_clauses_and_atomic_phrases():
    assert decompose("What was tested and how was it measured?")==["What was tested","how was it measured?"]
    assert decompose("1. Why?\n2. When?")==["Why?","When?"]
    assert decompose("Compare the selected research. Compare objectives, methods and limitations.",True)==["Objective","Method","Limitations"]
    assert len(decompose("What is the relation between rainfall and crop yield?"))==1
    assert len(decompose("How do the two methods differ in 2024?"))==1
    assert "2024" in decompose("What are the findings in 2024?")[0]


def test_numeric_guards():
    assert citation_conflict("The result is 4 ± 3.","The result is 4 ± 2 and 5 ± 3.")
    assert citation_conflict("The value was > 3.","The value was < 3.")
    assert not citation_conflict("The value was < 3.","The value was < 3.")
    ev=[dict(ref=1,text="The upper limit on regional emissions was < 5 kg.")]
    assert precise_statement("What upper limit on regional emissions was reported?",ev)
    assert not precise_statement("What upper limit on seasonal emissions was reported?",ev)


def stub_search(embed,library,names,question,*args):
    if "missing" in question:
        return [],False
    text="This study investigated how rainfall affected the seasonal harvest."
    return [dict(ref=1,text=text,original=text,source=names[0],chunk="C1",page=2,similarity=.7)],True


@pytest.mark.parametrize("mode",[FAST,CHECK])
def test_two_papers_same_local_id(monkeypatch,mode):
    monkeypatch.setattr("workflow.search",stub_search)
    def call(*args):
        if args[-1] is True:
            return '{"groundedness":5,"relevance":5,"completeness":5,"feedback":""}'
        return "This study investigated how rainfall affected the seasonal harvest [1]."
    r=run(None,{},["a","b"],"Compare the selected research. What did the rainfall affect?",mode,"m",compare=True,call=call)
    assert r["outcome"]=="accepted"
    assert [e["source"] for e in r["evidence"]]==["a","b"]
    assert [c["supported_by"] for c in r["claims"]]==[[1],[2]]
    assert "[2]" in r["parts"][1]["answer"]


def test_partial_retains_supported_claim_only(monkeypatch):
    monkeypatch.setattr("workflow.search",stub_search)
    r=run(None,{},["a"],"What did rainfall affect? What is missing?",FAST,"m",
          call=lambda *a:"This study investigated how rainfall affected the seasonal harvest [1].")
    assert r["outcome"]=="partial"
    assert len(r["claims"])==1 and "No verified answer" in r["answer"]


def test_error_is_isolated(monkeypatch):
    monkeypatch.setattr("workflow.search",stub_search)
    def call(model,context,prompt):
        if "What failed" in prompt:
            raise ValueError("bad response")
        return "This study investigated how rainfall affected the seasonal harvest [1]."
    r=run(None,{},["a"],"What failed? What did rainfall affect?",FAST,"m",call=call)
    assert r["outcome"]=="partial" and r["parts"][0]["trace"]["outcome"]=="error"
    assert "[2]" in r["answer"]


def test_general_comparison():
    assert decompose("Compare these papers.",True)==["Objective","Method","Findings"]
    assert decompose("Compare methodologies and datasets.",True)==["Method","Data"]
    assert "seasonal" in decompose("Compare seasonal rainfall.",True)[0]


def test_common_phrase():
    from requests_plan import contrasts
    pair=[dict(label="Method",paper=name,ok=True,answer=f"We examined seasonal rainfall [{i}].")
          for i,name in enumerate(["A","B"],1)]
    assert "seasonal rainfall” [1] [2]" in contrasts(pair)[0]
    pair[1]["ok"]=False
    assert "No complete comparison" in contrasts(pair)[0]


def test_single_sentence_needs_no_synthesis(monkeypatch):
    from workflow import write_overview
    monkeypatch.setattr("summary.synopsis_sources",lambda *args:[dict(ref=1,text="We measured rainfall.")])
    assert write_overview(dict(context=2048),[],[],[],lambda *a:pytest.fail("unexpected generation"))==("",[],[])


def test_ambiguous_findings_need_attribution():
    from tests.test_core import embed
    from document_processor import Chunk
    from summary import outline
    prior=Chunk("paper.pdf",3,"C2","A prior study analysed a different group. With repeated sampling, this technique achieves 91% accuracy.","Results")
    main=Chunk("paper.pdf",1,"C1","We show that repeated observations reveal seasonal patterns.","Abstract")
    rows,_,_=outline(embed,[prior],detailed=True)
    assert not next(r["ref"] for r in rows if r["topic"]=="Findings")
    rows,_,_=outline(embed,[main,prior],detailed=True)
    assert next(r["text"] for r in rows if r["topic"]=="Findings")==main.text


def test_current_aim_is_not_future_work():
    from tests.test_core import embed
    from document_processor import Chunk
    from summary import outline
    aim=Chunk("paper.pdf",1,"C1","In this study we hope to measure changes in community health.","Abstract")
    rows,_,_=outline(embed,[aim],detailed=True)
    assert not next(r["ref"] for r in rows if r["topic"]=="Future work")
