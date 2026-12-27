from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from evidroute import Decision
from evidroute.demo import EXAMPLES, POLICY, SPACE, embed, inspect_question
from evidroute.integrations import guard_langchain, guard_llamaindex, guard_openai


@pytest.mark.parametrize("adapter", [guard_openai, guard_langchain, guard_llamaindex])
def test_dispatch_only_after_support(adapter):
    dispatch = Mock(return_value=object())
    client = SimpleNamespace(
        responses=SimpleNamespace(create=dispatch), invoke=dispatch, query=dispatch
    )
    ask = adapter(client, POLICY, SPACE, embed)
    for missing in EXAMPLES[2:]:
        decision = ask(missing)
        assert isinstance(decision, Decision) and decision.abstain and decision.source is None
    with pytest.raises(ValueError):
        ask("")
    dispatch.assert_not_called()
    assert ask(EXAMPLES[0], model="demo") is dispatch.return_value
    if adapter is guard_openai:
        dispatch.assert_called_once_with(input=EXAMPLES[0], model="demo")
    else:
        dispatch.assert_called_once_with(EXAMPLES[0], model="demo")


def test_demo():
    assert [inspect_question(q)[0].abstain for q in EXAMPLES] == [False, False, True, True]
    for invalid in ["", "?", "A" * 513]:
        with pytest.raises(ValueError):
            inspect_question(invalid)
