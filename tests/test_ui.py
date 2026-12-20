from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest


@patch("llm.installed", return_value=["qwen2.5:3b"])
def test_navigation(mock_models):
    ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45).run()
    assert not ui.exception
    for title in ["Document Library", "Evaluation Dashboard", "About and Architecture"]:
        ui.sidebar.radio[0].set_value(title).run()
        assert not ui.exception
        assert any(t.value == ('About & Settings' if title=='About and Architecture' else title) for t in ui.title)


@patch("llm.installed", return_value=["qwen2.5:3b"])
@patch.dict("os.environ", {"RESEARCHLENS_TEST_FIXTURES":"1"})
def test_sample_selection(mock_models):
    ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                           default_timeout=45).run()
    with patch("evaluate.library_from_samples", return_value={"a.txt": ([], None), "b.txt": ([], None)}):
        # Replace the encoder as well so no weights or network are needed.
        with patch("retrieval.encoder", return_value=object()):
            next(b for b in ui.button if b.label == "Load synthetic samples").click().run()
            assert not ui.exception
            assert len(ui.multiselect[0].value) == 2
            ui.segmented_control[0].set_value("Compare").run()
            assert not ui.exception and len(ui.multiselect[0].value) == 2

@patch("llm.installed",return_value=["qwen2.5:3b"])
def test_settings_survive_navigation(mock_models):
    ui=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=50).run()
    ui.sidebar.radio[0].set_value("Evaluation Dashboard").run()
    ui.sidebar.slider[0].set_value(5).run()
    ui.sidebar.radio[0].set_value("Research Assistant").run()
    assert ui.session_state["settings"]["k"]==5
    ui.sidebar.radio[0].set_value("Evaluation Dashboard").run()
    assert ui.sidebar.slider[0].value==5
    assert not any(r.label=="Data source" for r in ui.radio)
    for view in ["Saved evaluations","New evaluation","Session activity"]:
        ui.segmented_control[0].set_value(view).run()
        assert not ui.exception


@patch("llm.installed",return_value=["qwen2.5:3b"])
@patch.dict("os.environ", {"RESEARCHLENS_TEST_FIXTURES":"1"})
def test_summary_in_shared_workspace(mock_models):
    from tests.test_core import embed
    from retrieval import build
    from document_processor import process
    data = build(embed,process("demo.txt",b"We propose a procedure to measure river levels."))
    ui=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=45).run()
    with patch("evaluate.library_from_samples",return_value={"demo.txt":data}),patch("retrieval.encoder",return_value=embed):
        next(b for b in ui.button if b.label=="Load synthetic samples").click().run()
        ui.segmented_control[0].set_value("Summarise").run()
        next(b for b in ui.button if b.label=="Run research").click().run()
        assert not ui.exception and ui.session_state["records"][-1]["summary_stats"]["chunks_scanned"]==1
        ui.sidebar.radio[0].set_value("Evaluation Dashboard").run()
        assert ui.session_state["library"] and not ui.exception
        next(r for r in ui.radio if r.label=="Manual correctness").set_value("Correct").run()
        assert "Correct" in ui.session_state["manual"].values()
