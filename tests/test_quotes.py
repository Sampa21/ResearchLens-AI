from verification import quote_instead
from workflow import clean_answer


def test_excerpt_guard():
    passage = "The survey included 15 rural hospitals."
    row = dict(claim="Researchers included 15 rural hospitals", supported_by=[],
               checks=[dict(ref=1, verdict="unclear")])
    assert quote_instead([row],[dict(text=passage)]) == passage[:-1]+" [1]."
    assert not quote_instead([row],[dict(text=passage.replace("15","16"))])
    row["checks"][0]["verdict"] = "contradiction"
    assert not quote_instead([row],[dict(text=passage)])


def test_reference_group():
    assert clean_answer("Result [1, 3].") == "Result [1] [3]."
