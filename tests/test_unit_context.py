from signals import unit_match
from answer_fit import direct


def test_units_preserve_subject():
    q="What was the rotor speed in revolutions per minute?"
    assert unit_match(q,"The rotor speed was 700 rpm.")
    assert not unit_match(q,"The vehicle speed was 700 rpm.")
    assert not unit_match(q,"The rotor speed was 700 Hz.")


def test_quantity_extraction():
    text="The average cargo load was 12 kg."
    assert direct("What was the average cargo load in kilograms?",[dict(ref=1,text=text,similarity=.8)])==text[:-1]+" [1]."
