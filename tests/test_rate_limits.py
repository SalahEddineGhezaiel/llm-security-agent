"""Groq's 429s: wait for the per-minute limits, switch model for the daily one, and record both in the budget."""
import asyncio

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

    def install(too_large=(), **limits):
        fake = FakeGroq(too_large, **limits)
        fake.install(monkeypatch.setattr)
        return fake
    return install


def ask(**used):
    """One call in the fast role: the charged budget."""
    _, budget = asyncio.run(research.ask(llm.fast_chat_model(), FAST, Budget(**used), "system", "user"))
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
    with pytest.raises(research.RateLimited, match=FAST):
        ask()


def test_a_wait_past_the_cap_is_not_started(groq_with):
    fake = groq_with(fast=[{"retry-after": "30"}])
    budget = ask(rate_limit_wait_s=100)  # 20 s left of 120
    assert fake.asked == [FAST, STRONG]  # no sleep and no retry: straight to the fallback
    assert budget.rate_limit_wait_s < 101


def test_a_wait_within_the_cap_is_taken(groq_with):
    fake = groq_with(fast=[PER_MINUTE])
    assert ask(rate_limit_wait_s=118.5).rate_limit_wait_s >= 119.5 and fake.asked == [FAST, FAST]


@pytest.fixture
def one_passage(monkeypatch):
    chunk = Chunk(id="p1", text="t", source="a.pdf", title="A", section="s", page_start=1, page_end=1, score=0.9)
    monkeypatch.setattr(server, "search", lambda query, k=4: [chunk])


def test_run_stops_cleanly_when_both_models_are_limited(groq_with):
    groq_with(fast=DAILY, strong=DAILY)
    final = asyncio.run(research.run("How to stop injection?", server=server.mcp))["final"]
    assert (final.answer, final.stop_reason, final.confidence) == (research.RATE_LIMITED, "rate_limit", "low")
    assert final.stop_detail == f"Rate limit for {FAST}" and final.budget_used.llm_calls == 0


def test_answer_is_kept_when_the_judge_is_rate_limited(groq_with, one_passage, monkeypatch):
    fake = groq_with()
    real = fake.answer

    def limited_after_the_answer(request):
        if fake.asked.count(STRONG) == 1:  # the answer is written: from now on both models refuse
            fake.limits = {FAST: DAILY, STRONG: DAILY}
        return real(request)
    monkeypatch.setattr(fake, "answer", limited_after_the_answer)
    fake.install(monkeypatch.setattr)
    state = asyncio.run(research.run("How to stop injection?", server=server.mcp))
    final = state["final"]
    assert (final.answer, final.stop_reason, final.confidence) == ("Treat it as data [1].", "rate_limit", "low")
    assert "not checked" in final.stop_detail and final.sources


def test_whole_run_on_the_fallback(groq_with, one_passage):
    # bind_tools and with_structured_output must reach both models
    fake = groq_with(fast=DAILY)
    state = asyncio.run(research.run("How to stop injection?", server=server.mcp))
    final = state["final"]
    assert final.answer == "Treat it as data [1]." and fake.asked.count(STRONG) == 4
    # the router, the grader and the judge; the answer is the strong model's own job, not a fallback
    assert (final.budget_used.llm_calls, final.budget_used.fallback_calls) == (4, 3)
    assert state["trace_id"] is None  # tracing is off in the tests


def test_request_too_large_is_not_retried_waited_for_or_sent_to_the_fallback(groq_with, one_passage):
    fake = groq_with(too_large=[FAST])
    final = asyncio.run(research.run("How to stop injection?", server=server.mcp))["final"]
    assert fake.asked == [FAST]  # one request: no SDK retry, no wait, no gpt-oss-120b (same 8K limit)
    assert (final.answer, final.stop_reason, final.confidence) == (research.TOO_LARGE, "request_too_large", "low")
    assert final.stop_detail.startswith("Request too large for model `openai/gpt-oss-20b` service tier")  # no org id
    assert final.budget_used.rate_limit_wait_s == 0 and final.budget_used.llm_calls == 0
