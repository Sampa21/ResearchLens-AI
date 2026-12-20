from unittest.mock import Mock
import numpy as np
import pytest
from verification import check_claims, render_supported, split_claims
from summary import outline
from evidence import search
from tests.test_core import embed,library,good,bad
from document_processor import process
from retrieval import build


def test_only_the_cited_passage_is_checked():
    predict = Mock(return_value=[[.9,.04,.06]])
    rows = check_claims("The lamp is green [2].", [{"text":"The lamp is green."},
                                                  {"text":"The lamp is red."}],predict)
    predict.assert_called_once_with([("The lamp is red.","The lamp is green")])
    assert not rows[0]["supported_by"]


def test_two_claims_and_redundant_source():
    rows = check_claims("Trees grew [1] [2]. Water rose [2].",
                        [{"text":"Growth of trees."},{"text":"Water went up."}],
                        lambda pairs:[[0,.98,.02],[0,.1,.9],[0,.93,.07]])
    assert render_supported(rows)=="Trees grew [1]. Water rose [2]."


def test_compound_claim():
    assert len(list(split_claims("Cats grew, whereas dogs shrank [1]."))) == 2


def test_quantity_guard():
    assert not check_claims("There were 17 birds [1].",[{"text":"There were 16 birds."}])[0]["supported_by"]


def test_unrelated_retrieval_expands_first():
    class Zero:
        def encode(self,texts,**kwargs):
            return np.zeros((len(texts),2))
    trace=[]
    _,ok=search(Zero(),library,["a.txt"],"Who makes telescopes?",3,2048,False,"",trace,print)
    assert not ok and [r["stage"] for r in trace]==["initial","expanded"]


def test_paper_reduction_covers_later_sections():
    data = b"""Abstract
We aim to study seasonal changes in air quality.
Methodology
The procedure used a portable sensor at street level.
We collected samples from seven different sites.
Results
Our results show lower concentrations near parks.
Limitations
The design was limited to a single urban neighbourhood.
Conclusion
We plan to extend the survey to rural communities."""
    chunks=process("survey.txt",data)
    notes,ev,stats=outline(embed,chunks)
    assert stats["chunks_scanned"]==len(chunks)
    assert len(notes)==6 and all(n["ref"] for n in notes)
    assert all(e["text"] in e["original"] for e in ev)


def test_no_invented_summary_fields():
    notes,ev,_=outline(embed,process("short.txt",b"We propose an algorithm for matching locations."))
    assert ev and notes[-1]["ref"] is None

from workflow import run, CHECK, FAST


def test_decline_before_inference():
    call=Mock()
    r=run(embed,library,["a.txt"],"cat",FAST,"mock",call=call)
    assert r["outcome"]=="abstained" and not call.called


def test_followup_context_affects_search():
    r=run(embed,library,["b.txt"],"What did it eat?",FAST,"mock",previous="cat",call=Mock(return_value="cat [1]"))
    assert "cat" in r["searches"][0]["query"]


def test_revision_audit_trail():
    call=Mock(side_effect=["cat [1]",bad,"cat [1]",good])
    r=run(embed,library,["b.txt"],"cat",CHECK,"mock",call=call)
    assert len(r["attempts"])==2 and r["searches"][-1]["stage"]=="feedback"


def test_verified_summary():
    lib={"x":build(embed,process("example.txt",b"We propose an algorithm for matching locations."))}
    r=run(embed,lib,["x"],"Summarise the paper.",CHECK,"mock",call=Mock(return_value=good))
    assert r["outcome"]=="accepted" and r["summary_stats"]["chunks_scanned"]==1

def test_exact_sentence_in_longer_passage():
    rows = check_claims("F1 is the harmonic mean [1].",
                        [{"text":"Other text. F1 is the harmonic mean. More text."}], Mock(side_effect=AssertionError))
    assert rows[0]["supported_by"] == [1]
