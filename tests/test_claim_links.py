from unittest.mock import Mock
import pytest
from verification import check_claims
from answer_fit import direct

@pytest.mark.parametrize("claim,passage",[
    ("The change was 3.4 kg","The change was -3.4 kg."),
    ("The length was 12 km","The length was 12 m."),
    ("The percentage was 12%","The group size was 12."),
    ("ABC stands for Alpha Beta Cloud","The ABC system runs in the cloud."),
])
def test_veto_even_when_entailment_would_pass(claim,passage):
    judge=Mock(return_value=[[0,.99,.01]])
    assert not check_claims(claim+" [1].",[{"text":passage}],judge)[0]["supported_by"]
    judge.assert_not_called()


def test_expansion_has_own_citation():
    evidence=[dict(text="The new ABC system runs in the cloud.",ref=1,similarity=.9),
              dict(text="ABC stands for Alpha Beta Cloud.",ref=2,similarity=.6)]
    a=direct("What does ABC stand for?",evidence)
    assert a.endswith("[2].")
    assert check_claims(a,evidence)[0]["supported_by"]==[2]
