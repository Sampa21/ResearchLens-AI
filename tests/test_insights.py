import json
from unittest.mock import Mock

from document_processor import process
from insights import questions
from retrieval import build
from tests.test_core import embed, good
from workflow import CHECK, FAST, run


def test_insights_bind_to_selected_passages():
    text = (b"Our goal is to understand seasonal rainfall variations. "
            b"We introduce a new sensor for measuring rainfall. "
            b"We find higher rainfall in coastal areas during winter.")
    library = {name: build(embed, process(name, text)) for name in ("a.txt", "b.txt")}
    ideas = json.dumps(dict(gap="How does coastal rainfall vary across winters?",
                            direction="Would unrelated observations be replicated?"))
    for mode in (FAST, CHECK):
        call = Mock(side_effect=[good, ideas] if mode == CHECK else [ideas])
        row = run(embed,library,["b.txt"],"Research Insights.",mode,"local",depth="Insights",call=call)
        assert row["citation_valid"] and row["outcome"]=="accepted"
        assert bool(row["reviews"]) == (mode == CHECK)
        assert len(row["ideas"]) == 1 and row["ideas"][0]["ref"] == 3
        assert row["summary"][-1]["ref"] is None
        for e in row["evidence"]:
            assert e["source"]=="b.txt" and e["text"] in e["original"]


def test_avoid_unsupported_suggestions():
    call = Mock()
    result = dict(evidence=[],summary=[],model="local",context=2048)
    assert not questions(result,call)
    call.assert_not_called()
    result["evidence"] = [dict(ref=i,text="Higher coastal rainfall.",page=i) for i in (1,2)]
    result["summary"] = [dict(topic="Important findings",ref=1)]
    for answer in ("bad JSON",json.dumps(dict(gap="How did coastal rainfall increase 40%?",
                                              direction="Could soil depths be tested?"))):
        call.return_value=answer
        assert not questions(result,call)
