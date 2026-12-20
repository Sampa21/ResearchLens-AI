from unittest.mock import Mock
from retrieval import build
from document_processor import process
from tests.test_core import embed, good
from workflow import run, FAST, CHECK
from comparison import axes_for

def test_axes():
    assert axes_for("Contrast methods and datasets") == ["Method","Data"]


def test_scoped_comparison():
    library={n:build(embed,process(n,t)) for n,t in [
        ("a.txt",b"Our goal is to measure rainfall on distant islands."),
        ("b.txt",b"Our goal is to measure tides in coastal wetlands.")]}
    for style in [FAST,CHECK]:
        r=run(embed,library,list(library),"Contrast the goals",style,"mock",compare=True,call=Mock(return_value=good))
        assert r["outcome"]=="accepted"
        assert "rainfall" in r["answer"] and "tides" in r["answer"]
        assert [c["supported_by"] for c in r["claims"]]==[[1],[2]]
        assert len(r["evidence"])==2
