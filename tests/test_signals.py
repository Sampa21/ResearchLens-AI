from signals import evidence_score, stems
from document_processor import process

def test_sentence_cooccurrence():
    q="Which rivers flooded?"
    both, apart = [process("x.txt",s)[0] for s in (b"Rivers flooded overnight.",b"Rivers changed course. Areas flooded overnight.")]
    assert evidence_score(stems(q),both,q)>evidence_score(stems(q),apart,q)


def test_suffixes():
    assert stems("completed") & stems("completing")
