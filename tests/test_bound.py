import pytest
from facts import assemble, Fact
from workflow import citations


def evidence():
    return [dict(source=n,ref=i,chunk="C1", original=t) for i,(n,t) in enumerate([
        ("a","They measured 5.2 × 10−9 kg [71]."),
        ("b","The measured value was 1.2 ± 0.1 mg.")],1)]


def select(callback):
    return assemble(evidence(),["a","b"],"Compare the measurements.","","demo",2048,True,callback)


def test_local_ids_do_not_cross_papers():
    r=select(lambda *args:["F1"])
    assert citations(r["answer"],evidence(),True)
    assert "[71]" not in r["answer"]
    assert "5.2 × 10−9 kg" in r["answer"] and "1.2 ± 0.1 mg" in r["answer"]
    assert [f["supported_by"] for f in r["claims"]]==[[1],[2]]


def test_boundaries_and_provenance():
    source=evidence()
    text=source[0]["original"]
    assert not Fact(2,"a","C1",0,text).verified(source)
    assert not Fact(1,"a","C1",1,text).verified(source)
    assert not Fact(1,"a","C1",0,text.replace("−9","9")).verified(source)


@pytest.mark.parametrize("ids",[[],["F2"],["F1","x"],[1],"F1",["F1"]*3])
def test_invalid_selection(ids):
    assert not select(lambda *args:ids)


def test_partial_has_explicit_missing_paper():
    r=select(lambda *args:["F1"] if args[-1]["F1"].source=="a" else [])
    assert r["missing"]==["b"]
    assert not citations(r["answer"],evidence(),True)


def test_power_and_unit_stay_with_coefficient():
    from verification import citation_conflict
    text="The estimates were 2e-4 mg and 3e-5 kg."
    assert citation_conflict("Measured 2e-5 mg",text)
    assert citation_conflict("Measured 2e-4 kg",text)
    assert not citation_conflict("Measured 2e-4 mg",text)


def test_recovery_does_not_reuse_rejected_draft(monkeypatch):
    import workflow
    ev=evidence()
    ev[0]["text"]=ev[0]["original"]
    monkeypatch.setattr(workflow,"search",lambda *args:(ev[:1],True))
    r=workflow.run(None,{},["a"],"What did they measure?",workflow.FAST,"mock",
                   call=lambda *a:"Invented [99].",selector=lambda *a:["F1"])
    assert r["outcome"]=="accepted" and "Invented" not in r["answer"]
    assert r["attempts"][0]["rejected_draft"]["answer"]=="Invented [99]."
