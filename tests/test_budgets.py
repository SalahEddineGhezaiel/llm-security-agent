import pytest
from pydantic import ValidationError

from src.core.budgets import Budget


def test_charge_returns_a_copy_and_adds_up():
    start = Budget()
    used = start.charge(llm_calls=1, tokens=100, seconds=0.5).charge(llm_calls=2, tool_calls=1, tokens=50)
    assert (used.llm_calls, used.tool_calls, used.tokens, used.seconds) == (3, 1, 150, 0.5)
    assert start == Budget()


def test_calls_may_reach_their_limit_but_not_pass_it():
    b = Budget(max_llm_calls=5, llm_calls=3, max_tool_calls=2, tool_calls=1)
    assert b.short_of(llm_calls=2, tool_calls=1) is None
    assert b.short_of(llm_calls=3) == "LLM calls 3/5, 3 more needed"
    assert b.short_of(tool_calls=2) == "tool calls 1/2, 2 more needed"


def test_tokens_and_seconds_stop_any_further_work():
    assert Budget(tokens=39_999).short_of() is None
    assert Budget(tokens=41_200).short_of() == "tokens 41,200/40,000"
    assert Budget(seconds=180).short_of() == "seconds 180/180"


def test_a_budget_too_small_to_route_and_answer_is_refused():
    with pytest.raises(ValidationError):
        Budget(max_llm_calls=1)
