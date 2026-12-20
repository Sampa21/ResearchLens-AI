from io import BytesIO
from unittest.mock import Mock
import numpy as np
import pytest
import requests
from pypdf import PdfWriter
from pydantic import ValidationError
from document_processor import process
from retrieval import build, retrieve
from llm import Review, installed
from workflow import CHECK, FAST, citations, run


class FakeEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[1, 0] if "cat" in t else [0, 1] for t in texts])


embed = FakeEncoder()
library = {name: build(embed, process(name, text)) for name, text in
           [("a.txt", b"dog"), ("b.txt", b"cat")]}
good = Review(groundedness=5, relevance=4, completeness=4, feedback="ok").model_dump_json()
bad = good.replace("5", "1")


def test_chunks():
    parts = process("a.txt", b"abcdefghij", 6, 2)
    assert [c.text for c in parts] == ["abcdef", "efghij"]
    assert (parts[1].source, parts[1].page, parts[1].id) == ("a.txt", None, "C2")


def test_pdf_pages(monkeypatch):
    import document_processor
    reader = Mock()
    reader.pages = [Mock(), Mock()]
    for page in reader.pages:
        page.extract_text.return_value = "hello"
    monkeypatch.setattr(document_processor, "PdfReader", lambda stream: reader)
    assert [c.page for c in process("demo.pdf", b"")] == [1, 2]


def test_scan():
    pdf = PdfWriter()
    pdf.add_blank_page(200, 200)
    stream = BytesIO()
    pdf.write(stream)
    with pytest.raises(ValueError, match="OCR"):
        process("scan.pdf", stream.getvalue())


@pytest.mark.parametrize("name", ["x.pdf", "x.txt", "x.doc"])
def test_bad_files(name):
    with pytest.raises(ValueError):
        process(name, b" ")


def test_search():
    assert retrieve(embed, library, library, "cat", 1)[0][0].source == "b.txt"
    assert len(retrieve(embed, library, library, "cat", 1, True)) == 2


@pytest.mark.parametrize("text,valid", [("yes [1]", True), ("no", False), ("[1]", False),
                                        ("yes [2]", False), ("yes [1] [X]", False)])
def test_cites(text, valid):
    assert citations(text, [{"source": "a"}]) == valid


@pytest.mark.parametrize("raw", ["broken", "{}", good.replace("5", "9")])
def test_schema(raw):
    with pytest.raises(ValidationError):
        Review.model_validate_json(raw)


@pytest.mark.parametrize("mode,replies,outcome", [
    (CHECK, ["cat [1]", bad, "cat [1]", good], "accepted"),
    (CHECK, ["cat [1]", bad, "cat [1]", bad], "abstained"),
    (CHECK, ["no", "bad [8]"], "abstained"),
    (CHECK, ["cat [1]", "invalid"], "error"),
    (CHECK, ["INSUFFICIENT"], "abstained"),
    (FAST, ["cat [1]"], "accepted"),
    (FAST, [requests.Timeout()], "error")])
def test_flow(mode, replies, outcome):
    call = Mock(side_effect=replies)
    result = run(embed, library, library, "cat", mode, "mock", call=call)
    assert result["outcome"] == outcome
    assert result["revisions"] <= 1
    assert call.call_count == len(replies)


def test_offline(monkeypatch):
    monkeypatch.setattr(requests, "get", Mock(side_effect=requests.ConnectionError))
    assert installed() is None

def test_real_pdf_text():
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    for word in ["Alpha", "Beta"]:
        page = writer.add_blank_page(300, 300)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 14 Tf 20 100 Td ({word}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    data = BytesIO()
    writer.write(data)
    chunks = process("paper.pdf", data.getvalue())
    assert [(c.page, c.text) for c in chunks] == [(1, "Alpha"), (2, "Beta")]


def test_comparison_requires_both():
    evidence = [{"source": "a"}, {"source": "b"}]
    assert not citations("A [1]", evidence, True)
    assert citations("A [1] and B [2]", evidence, True)
