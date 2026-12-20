from unittest.mock import patch
from streamlit.testing.v1 import AppTest


@patch("llm.installed",return_value=["qwen2.5:3b"])
@patch.dict("os.environ", {"RESEARCHLENS_TEST_FIXTURES":"1"})
def test_comparison_passages_visible_after_abstention(_):
    ui = AppTest.from_file("../app.py",default_timeout=45).run()
    names = ["A.txt","B.txt"]
    passages = [dict(source=n,ref=i,page=None,text="Evidence from "+n) for i,n in enumerate(names,1)]
    result = dict(mode="Fast RAG",outcome="abstained",seconds=1,scope=names,
                  question="Compare the selected research.",evidence=passages)
    with patch("evaluate.library_from_samples",return_value={n:([],None) for n in names}), \
         patch("retrieval.encoder",return_value=object()), patch("workflow.run",return_value=result):
        next(b for b in ui.button if b.label=="Load synthetic samples").click().run()
        ui.segmented_control[0].set_value("Compare").run()
        next(b for b in ui.button if b.label=="Run research").click().run()
        assert not ui.exception
        view = next(e for e in ui.expander if e.label=="Read papers side by side")
        assert all(any(t.value=="Evidence from "+n for t in view.text) for n in names)
