from unittest.mock import patch, Mock
import pytest
from llm import generate


@patch("llm.requests.post")
def test_truncation_never_releases_partial_answer(post):
    post.return_value.json.return_value={"done_reason":"length","response":"Unfinished [1]"}
    with pytest.raises(ValueError,match="output limit"):
        generate("local",2048,"example")
    assert post.call_count==1


@patch("llm.requests.post")
def test_short_review_retry_on_truncation(post):
    response=post.return_value
    response.json.side_effect=[{"done_reason":"length","response":"{"},
                               {"done_reason":"stop","response":"complete"}]
    assert generate("local",2048,"evidence",True)=="complete"
    assert post.call_count==2
    assert post.call_args.kwargs["json"]["format"]["properties"]["feedback"]["maxLength"]==120
