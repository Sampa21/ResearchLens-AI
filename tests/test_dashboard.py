from datetime import date, timedelta
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from tests.test_store import Model
import document_store as store
from evaluation_ui import FAST, CHECK, history, exported


def field(items,label):
    return next(i for i in items if i.label==label)


@patch("llm.installed",return_value=["qwen2.5:3b"])
def test_evaluation_dashboard(_):
    uid,_=store.save("a.txt",b"Annual rainfall was measured in four regions.",Model)
    store.save("b.txt",b"Temperature was sampled monthly.",Model)
    ui=AppTest.from_file("../app.py",default_timeout=45).run()
    ui.sidebar.radio[0].set_value("Evaluation Dashboard").run()
    ui.segmented_control[0].set_value("New evaluation").run()
    def fake(model,library,names,q,mode,*args):
        assert names==["b.txt"] and q=="How often?"
        return dict(scope=names,question=q,mode=mode,model="test",answer="No evidence",outcome="abstained",
                    seconds=1.25,claims=[],evidence=[],reviews=[],attempts=[],searches=[],revisions=0,
                    citation_valid=None,reason="Insufficient evidence")
    with patch("retrieval.encoder",return_value=Model()),patch("evaluation_ui.run",side_effect=fake):
        field(ui.selectbox,"Document to evaluate").set_value("b.txt").run()
        ui.text_area[0].set_value("How often?")
        ui.text_area[1].set_value("=Monthly")
        ui.checkbox[0].check()
        field(ui.button,"Run evaluation").click().run()
    assert not ui.exception
    assert [r["mode"] for r in history()]==[FAST,CHECK]
    ui.segmented_control[0].set_value("Saved evaluations").run()
    assert not ui.exception
    assert [m.value for m in ui.metric][:3]==["1","0","2"]
    field(ui.selectbox,"Document").set_value("b.txt")
    field(ui.selectbox,"Task").set_value("Evaluation")
    field(ui.selectbox,"Answer mode").set_value("Verified Answer").run()
    assert ui.metric[2].value=="1"
    field(ui.radio,"Manual correctness").set_value("Incorrect").run()
    assert history()[1]["rating"]=="Incorrect"
    assert "'=Monthly" in exported(history()).decode("utf-8-sig")
    ui.date_input[0].set_value(date.today()-timedelta(days=1)).run()
    assert not ui.exception and not ui.metric
    store.delete(uid)
    assert len(history())==2
    store.delete(store.catalog()[0]["id"])
    assert not history()
