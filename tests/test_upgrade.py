from pathlib import Path
from unittest.mock import patch, Mock
from streamlit.testing.v1 import AppTest
from document_processor import process
from retrieval import focus, retrieve
from workflow import citations
from tests.test_core import embed, library


def test_clean_and_headings():
    chunks = process("doc.txt", "3.2 Methodology\nclassiﬁer pre-\ndictions".encode())
    assert "classifier predictions" in chunks[0].text
    assert chunks[0].section == "3.2 Methodology"


def test_per_sentence_references():
    assert not citations("First [1]. Another claim.", [{"source": "doc"}])


def test_decomposition():
    chunks = process("100.txt", b"ABC ABC is our method.")
    assert "XYZ" not in focus("How do ABC and XYZ work?", "100.pdf", chunks, True)


def test_lexical_ranking():
    from retrieval import build
    lib = {n: build(embed, process(n, t)) for n,t in
           [("b.txt", b"dog"), ("a.txt", b"elephant")]}
    assert retrieve(embed, lib, list(lib), "elephant", 1)[0][0].source == "a.txt"


@patch("llm.installed", return_value=["qwen2.5:3b"])
@patch.dict("os.environ", {"RESEARCHLENS_TEST_FIXTURES":"1"})
def test_upload_after_samples(models):
    ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                           default_timeout=45).run()
    with patch("retrieval.encoder", return_value=embed), patch("retrieval.build", return_value=library["a.txt"]), patch("evaluate.library_from_samples",return_value=library):
        next(b for b in ui.button if b.label=="Load synthetic samples").click().run()
        ui.sidebar.radio[0].set_value("Document Library").run()
        ui.file_uploader[0].set_value([("new.txt",b"cat","text/plain")]).run()
        assert not ui.exception
        ui.sidebar.radio[0].set_value("Research Assistant").run()
        assert ui.multiselect[0].value == ["new.txt"]
        assert list(ui.session_state["library"]) == ["new.txt"]
        ui.sidebar.radio[0].set_value("Document Library").run()
        next(b for b in ui.button if b.label=="Clear library").click().run()
        assert not ui.session_state["papers"] and ui.session_state["samples"]
