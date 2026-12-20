from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


@patch("llm.installed", return_value=["qwen2.5:3b"])
def test_dashboard_hides_development_sources(mock_models):
    ui = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=60).run()
    ui.sidebar.radio[0].set_value("Evaluation Dashboard").run()
    assert not ui.exception
    assert not any(r.label=="Data source" for r in ui.radio)
