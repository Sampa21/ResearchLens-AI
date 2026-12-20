from types import SimpleNamespace
from retrieval import task_priority
from summary import outline
from tests.test_core import embed
from document_processor import process


def test_prefer_application_over_byline():
    def item(text):
        return (.3,SimpleNamespace(page=1,text=text,section=""),.3,set())
    assert task_priority(item("We demonstrate a navigation task.")) > task_priority(item("Navigation tasks by developer@example.com"))


def test_proposed_future_method_is_not_current_method():
    text = b"We plan to apply another algorithm in future work. We introduce a model for navigating forests."
    notes,_,_ = outline(embed,process("demo.txt",text))
    topics = {r["topic"]:r["text"] for r in notes}
    assert "introduce" in topics["Method"]
    assert "plan" in topics["Future work"]
