from summary import outline
from tests.test_core import embed
from document_processor import process


def test_primary_findings_and_concrete_future_work():
    text=b"""Abstract
Experimental results on three sites show that our new procedure outperforms the baseline.
Discussion
A small pilot trial achieves slightly higher accuracy in April.
We hope this work will benefit future research.
We plan to expand the trial to additional rural areas next year."""
    rows,_,_=outline(embed,process("trial.txt",text))
    topics={r["topic"]:r["text"] for r in rows}
    assert "outperforms" in topics["Findings"]
    assert "rural" in topics["Future work"]
