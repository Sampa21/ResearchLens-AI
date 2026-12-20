from answer_fit import fit, direct, boost
from verification import check_claims
from workflow import citations


def test_wrong_event_and_cardinality():
    q="Which two sites reported event RX555?"
    assert fit(q,"The sites remained open in April.")
    assert fit(q,"One site reported RX555.")
    assert not fit(q,"Paris and London reported RX555.")


def test_count_needs_quantity():
    assert fit("How many birds were recorded?", "Birds were recorded.")


def test_exact_claim_has_a_real_source():
    e=[dict(text="The monthly rainfall rate was 15.3 units in winter.",source="x",similarity=.8,ref=1)]
    a=direct("What was the winter rainfall rate?",e)
    assert citations(a,e)
    assert check_claims(a,e)[0]["supported_by"]==[1]
    assert not direct("What was the unemployment rate in spring?",e)


def test_entity_overlap():
    q="Which stations registered RX555?"
    assert boost(q,"Two stations registered RX555.",False)>boost(q,"The stations shared power.",True)
