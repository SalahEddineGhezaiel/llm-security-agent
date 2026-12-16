"""Groq's 429s: wait for the per-minute limits, switch model for the daily one, and record both in the budget."""
import asyncio

import groq
import pytest

from src.agents import research
from src.core import llm
from src.core.budgets import Budget
from src.core.config import Settings
from src.mcp_server import server
from src.rag import Chunk
from tests.fake_groq import DAILY, FAST, PER_MINUTE, STRONG, FakeGroq


@pytest.fixture
def groq_with(monkeypatch):
    test_settings = Settings(_env_file=None, groq_api_key="test", fast_model=FAST, llm_model=STRONG)
    monkeypatch.setattr(llm, "settings", test_settings)
    monkeypatch.setattr(research, "settings", test_settings)

    def install(**limits):
        fake = FakeGroq(**limits)
        fake.install(monkeypatch.setattr)
        return fake
    return install


def ask():
    """One call in the fast role: the charged budget."""
    _, budget = asyncio.run(research.ask(llm.fast_chat_model(), FAST, Budget(), "system", "user"))
    return budget


def test_per_minute_limit_waits_and_the_wait_is_not_agent_time(groq_with):
    fake = groq_with(fast=[PER_MINUTE, PER_MINUTE])
    budget = ask()
    assert fake.asked == [FAST] * 3 and budget.fallback_calls == 0  # it waited instead of switching
    assert 2 <= budget.rate_limit_wait_s < 3
    assert budget.seconds < 1.5  # would be over 2 with the waits


def test_daily_limit_switches_to_the_strong_model(groq_with):
    fake = groq_with(fast=DAILY)
    budget = ask()
    assert fake.asked == [FAST] * 3 + [STRONG]
    assert (budget.llm_calls, budget.fallback_calls) == (1, 1)


def test_no_limit_records_nothing(groq_with):
    fake = groq_with()
    budget = ask()
    assert fake.asked == [FAST] and (budget.rate_limit_wait_s, budget.fallback_calls) == (0, 0)


def test_both_models_limited_raises_the_rate_limit_error(groq_with):
    groq_with(fast=DAILY, strong=DAILY)
    with pytest.raises(groq.RateLimitError, match=FAST):
        ask()


def test_whole_run_on_the_fallback(groq_with, monkeypatch):
    # bind_tools and with_structured_output must reach both models
    fake = groq_with(fast=DAILY)
    chunk = Chunk(id="p1", text="t", source="a.pdf", title="A", section="s", page_start=1, page_end=1, score=0.9)
    monkeypatch.setattr(server, "search", lambda query, k=4: [chunk])
    state = asyncio.run(research.run("How to stop injection?", server=server.mcp))
    final = state["final"]
    assert final.answer == "Treat it as data [1]." and fake.asked.count(STRONG) == 3
    # the router and the grader; the answer is the strong model's own job, not a fallback
    assert (final.budget_used.llm_calls, final.budget_used.fallback_calls) == (3, 2)
    assert state["trace_id"] is None  # tracing is off in the tests
