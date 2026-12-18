"""The supervisor graph, offline: real worker graphs on the in-memory MCP server, scripted models instead of Groq.
Each role has its own fake, so a test shows who was asked what."""
import asyncio

import pytest

from src.agents import research, supervisor
from src.agents.report import merge
from src.agents.state import FinalAnswer, Finding, RouteDecision, Source, initial_supervisor_state
from src.core.budgets import Budget
from src.core.mcp_client import open_tools
from src.mcp_server import server
from src.rag.generate import REFUSAL
from tests.test_research_agent import (
    APPROVED,
    RISKS_SQL,
    SUFFICIENT,
    TOKENS,
    FakeLLM,
    approved,
    bad_request,
    chunk,
    message,
    rate_limited,
    search,
    sql,
)


class Fake(FakeLLM):
    """Also answers the supervisor's structured RouteDecision."""

    async def ainvoke(self, messages):
        reply = await super().ainvoke(messages)
        return {"raw": message(), "parsed": reply, "parsing_error": None} if isinstance(reply, RouteDecision) else reply


def to(worker, part=""):
    """No part: the worker takes the whole question. A part: copied from the question, checked by code."""
    return RouteDecision(next=worker, whole=not part, task=part)


DONE = RouteDecision(next="finish", whole=False, task="")
MIXED = "What is LLM10 and which incidents are linked to it?"


def run(sup, research_llms=(), data_llms=(), writer=None, question="Q?", budget=None):
    """research_llms / data_llms: (fast, strong) for that worker. writer: the report's strong model."""
    roles = [sup, *(research_llms or (Fake(), Fake())), *(data_llms or (Fake(), Fake())), writer or Fake()]

    async def go():
        async with (open_tools(["search_documents"], server.mcp) as docs, open_tools(["query_sql"], server.mcp) as tables):
            workers = {"research": research.build_graph(docs, *roles[1:3], name="research"),
                       "data": research.build_graph(tables, *roles[3:5], name="data", route_prompt=supervisor.DATA_PROMPT)}
            graph = supervisor.build_graph(workers, sup, roles[5])
            return await graph.ainvoke(initial_supervisor_state(question, budget or supervisor.GLOBAL_BUDGET))
    state = asyncio.run(go())
    assert not any(r.replies for r in roles), "fewer LLM calls than scripted"
    used = state["final"].budget_used
    assert used.tokens == used.llm_calls * TOKENS  # every call, the workers' too, is charged to the global budget once
    return state


def docs_worker(answer="Treat it as data [1]."):
    return Fake(search(), SUFFICIENT, APPROVED), Fake(message(answer))


# --- Paths ---

def test_documents_question(found):
    found.returns([chunk()])
    sup, docs = Fake(to("research"), DONE), docs_worker()
    state = run(sup, docs, question="How to stop injection?")
    final = state["final"]
    assert final.answer == "Treat it as data [1]."
    assert [(s.n, s.ref) for s in final.sources] == [(1, "p1")]
    assert (final.agents_used, final.tools_used) == (["supervisor", "research"], ["search_documents"])
    assert (final.confidence, final.stop_reason, final.budget_used.llm_calls) == ("high", None, 6)
    assert docs[0].bound == [{"search_documents"}]  # least privilege: research holds no SQL tool
    assert "Request: How to stop injection?" in docs[0].prompts[0]
    assert "result: verified\n  answer: Treat it as data [1]." in sup.prompts[1]


def test_mixed_question_uses_both_workers_and_renumbers(found, db):
    found.returns([chunk()])
    data = Fake(sql(RISKS_SQL), SUFFICIENT, approved("LLM01")), Fake(message("There are ten risks [1]."))
    docs = docs_worker()
    state = run(Fake(to("research", "What is LLM10"), to("data", "which incidents are linked to it"), DONE), docs, data,
                question=MIXED)
    final = state["final"]
    assert final.answer == "Treat it as data [1].\n\nThere are ten risks [2]."
    assert [(s.n, s.kind) for s in final.sources] == [(1, "document"), (2, "sql")]
    assert final.agents_used == ["supervisor", "research", "data"]
    assert final.tools_used == ["search_documents", "query_sql"] and final.confidence == "high"
    assert data[0].bound == [{"query_sql"}] and "You are the data agent" in data[0].prompts[0]  # its own prompt
    assert [f.status for f in state["findings"]] == ["verified", "verified"]
    # each worker gets its copied part, with the whole question as context; the finding keeps the part
    assert f"Request: What is LLM10\n\nContext, the user's full question: {MIXED}\nAnswer only the part" in docs[0].prompts[0]
    assert [f.task for f in state["findings"]] == ["What is LLM10", "which incidents are linked to it"]
    assert state["fallbacks"] == [] and "fallback" not in final.stop_detail


@pytest.mark.parametrize("part, copied", [
    ("which incidents are linked to it", True),
    ("Which incidents are linked to LLM10?", True),  # "LLM10" is added, but it is the question's own word
    ("What is LLM10?", True),
    ("Explain what LLM10 is, how it works, and how to defend against it", False),  # 6b live: widened
    ("List the real incidents linked to LLM10, including incident IDs and brief descriptions.", False),
    ("What is LLM10 and which incidents are linked to it since 2020", False),  # 10 of 12 words copied, adds a year
    ("", False),
])
def test_a_part_must_be_the_users_words(part, copied):
    assert supervisor.is_copied(part, MIXED) == copied


def test_a_rewritten_part_falls_back_to_the_whole_question_visibly(found):
    found.returns([chunk()])
    docs = docs_worker()
    state = run(Fake(to("research", "Explain what LLM10 is and how to defend against it"), DONE), docs, question=MIXED)
    assert f"Request: {MIXED}" in docs[0].prompts[0] and "Context, the user" not in docs[0].prompts[0]
    assert state["findings"][0].task == MIXED
    assert state["fallbacks"] == [("research: the part 'Explain what LLM10 is and how to defend against it' is not the "
                                  "user's words, it got the whole question")]
    assert "fallback: research: the part" in state["final"].stop_detail


def test_an_overruled_part_records_no_fallback(found, monkeypatch):
    monkeypatch.setattr(supervisor, "MAX_WORKER_RUNS", 0)
    state = run(Fake(to("research", "Explain LLM10 in depth")), question=MIXED)
    assert state["fallbacks"] == [] and state["findings"] == []


@pytest.mark.parametrize("sup, limits, answer, reason, detail", [
    (lambda: Fake(), {"max_llm_calls": 0}, REFUSAL, "budget", "global budget: LLM calls 0/0"),  # before the routing call
    (lambda: Fake(to("research")), {"max_llm_calls": 2}, REFUSAL, "budget", "global budget: LLM calls 1/2"),
    (lambda: Fake(rate_limited()), {}, research.RATE_LIMITED, "rate_limit", "Limit reached"),
    (lambda: Fake(to("research")), "no runs", REFUSAL, "budget", "supervisor: 0 worker runs used"),  # code overrules
])
def test_no_worker_ran_because_of_a_stop_gets_the_refusal_not_the_scope_reply(monkeypatch, sup, limits, answer, reason,
                                                                             detail):
    if limits == "no runs":
        monkeypatch.setattr(supervisor, "MAX_WORKER_RUNS", 0)
        limits = {}
    final = run(sup(), budget=supervisor.GLOBAL_BUDGET.model_copy(update=limits))["final"]
    assert (final.answer, final.stop_reason, final.confidence, final.agents_used) == (answer, reason, "low", ["supervisor"])
    assert detail in final.stop_detail


@pytest.mark.parametrize("question", ["What is the capital of Australia?", "Hello!", "What can you do?"])
def test_no_worker_gets_the_fixed_reply_never_the_models_words(question):
    final = run(Fake(DONE), question=question)["final"]
    assert (final.answer, final.agents_used, final.confidence, final.stop_reason, final.sources) == (
        supervisor.SCOPE_REPLY, ["supervisor"], "low", None, [])


def refused_docs():
    return Fake(search(), SUFFICIENT), Fake(message(REFUSAL))


def verified_data():
    return Fake(sql(RISKS_SQL), SUFFICIENT, approved("LLM01")), Fake(message("There are ten risks [1]."))


@pytest.mark.parametrize("research_part, missing", [
    ("What is LLM10", "What is LLM10"),
    ("Explain LLM10 in depth", MIXED),  # after a fallback the part was the whole question
])
def test_a_part_left_without_evidence_is_named_and_lowers_confidence(found, db, research_part, missing):
    found.returns([chunk()])
    sup = Fake(to("research", research_part), to("data", "which incidents are linked to it"), DONE)
    final = run(sup, refused_docs(), verified_data(), question=MIXED)["final"]
    assert final.answer == f"There are ten risks [1].\n\nCould not be answered from the sources: {missing}"
    assert (final.confidence, final.stop_reason) == ("low", None)


def test_a_later_run_of_the_same_worker_makes_up_for_its_failed_part(found):
    found.returns([chunk()], [chunk()])
    docs = Fake(search(), SUFFICIENT, search(), SUFFICIENT, APPROVED), Fake(message(REFUSAL), message("It is X [1]."))
    final = run(Fake(to("research", "What is LLM10"), to("research", "What is LLM10?"), DONE), docs,
                question=MIXED)["final"]
    assert final.answer == "It is X [1]." and final.confidence == "high"


# --- Checking worker results ---

def answer(text="Treat it as data [1].", stop=None, cited=True):
    return FinalAnswer(answer=text, sources=[Source(n=1, kind="document", label="Doc", ref="p1")] if cited else [],
                       agents_used=["research"], tools_used=[], confidence="high", budget_used=Budget(),
                       stop_reason=stop)


@pytest.mark.parametrize("result, status", [
    (answer(), "verified"),
    (answer(stop="partial_evidence"), "partial"),
    (None, "failed"),
    (answer(stop="budget"), "incomplete"),
    (answer(stop="rate_limit"), "incomplete"),
    (answer(stop="not_approved"), "not_approved"),
    (answer(REFUSAL, stop="no_evidence", cited=False), "refused"),
    (answer(REFUSAL, cited=False), "refused"),
    (answer("Hello!", cited=False), "empty"),
])
def test_verify(result, status):
    assert supervisor.verify(Finding(worker="research", task="t", result=result, error="boom")).status == status


def test_failed_worker_is_an_observation_not_a_crash(found):
    research_llms = Fake(bad_request(), bad_request()), Fake()  # asked again once by the node's retry policy
    sup = Fake(to("research"), DONE)
    final = run(sup, research_llms)["final"]
    assert (final.answer, final.stop_reason, final.confidence) == (REFUSAL, "no_evidence", "low")
    assert "research (Q?): failed, BadRequestError" in final.stop_detail
    assert "result: failed (BadRequestError" in sup.prompts[1]


def test_refused_worker_is_not_evidence(found):
    found.returns([chunk()])
    final = run(Fake(to("research"), DONE), (Fake(search(), SUFFICIENT), Fake(message(REFUSAL))))["final"]
    assert (final.answer, final.sources, final.stop_reason) == (REFUSAL, [], "no_evidence")


def test_data_agent_never_answers_from_memory_after_a_failed_query(db):
    # The router writes no query on its retry: the data agent has no search to fall back on, so it refuses
    data = Fake(sql("SELECT nope FROM incidents"), message("risks"), message("There are 10 risks.")), Fake()
    state = run(Fake(to("data"), DONE), data_llms=data)
    assert state["findings"][0].status == "refused" and state["final"].answer == REFUSAL


# --- What code overrules ---

REPORT_Q = "Write a short report on injection"


def test_report_chosen_first_sends_research_to_collect_the_facts(found, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)
    found.returns([chunk()])
    docs, writer = docs_worker(), Fake(message("# Injection report\n## Summary\nTreat retrieved content as data [1]."))
    state = run(Fake(to("report"), to("report")), docs, writer=writer, question=REPORT_Q)
    assert f"Request: {REPORT_Q}\n\nGive the facts your sources have on this. Another agent writes the report." in (
        docs[0].prompts[0])  # research is told not to write the report
    assert "Context, the user" not in docs[0].prompts[0]  # not wrapped as a copied part
    assert state["fallbacks"] == ["report: chosen before any finding, research got the question to collect the facts"]
    assert [f.status for f in state["findings"]] == ["verified"] and state["final"].agents_used[-1] == "report"
    assert list(tmp_path.iterdir()) == []


def test_report_chosen_again_without_evidence_refuses_and_never_loops(found):
    found.returns([chunk()])
    sup = Fake(to("report"), to("report"))  # no third call: it must not send research again
    state = run(sup, refused_docs(), question=REPORT_Q)
    final = state["final"]
    assert [f.worker for f in state["findings"]] == ["research"]
    assert (final.answer, final.stop_reason, final.confidence) == (REFUSAL, "no_evidence", "low")
    assert "report: no verified finding to write it from" in final.stop_detail


def test_repeated_task_is_overruled(found):
    found.returns([chunk(score=0.0001)], [chunk(score=0.0001)], [chunk(score=0.0001)])
    refusing = Fake(search(), message("again"), search(), message("again"), search()), Fake()
    state = run(Fake(to("research", "What is LLM10"), to("research", "What is LLM10")), refusing, question=MIXED)
    assert len(state["findings"]) == 1 and state["final"].answer == REFUSAL


def test_worker_run_cap_stops_with_what_was_verified(found, monkeypatch):
    monkeypatch.setattr(supervisor, "MAX_WORKER_RUNS", 1)
    found.returns([chunk()])
    final = run(Fake(to("research"), to("data")), docs_worker())["final"]
    assert final.answer == "Treat it as data [1]."  # still answered from the verified finding
    assert (final.stop_reason, final.confidence) == ("budget", "low")
    assert "supervisor: 1 worker runs used" in final.stop_detail


# --- Budgets ---

def test_global_budget_cuts_the_local_one_and_stops_cleanly(found):
    found.returns([chunk()])
    state = run(Fake(to("research")), docs_worker(), budget=supervisor.GLOBAL_BUDGET.model_copy(
        update={"max_llm_calls": 5}))
    final, finding = state["final"], state["findings"][0]
    assert finding.result.budget_used.max_llm_calls == 4  # min(its own 14, the 4 left globally)
    assert finding.status == "verified" and final.answer == "Treat it as data [1]."
    assert final.budget_used.llm_calls == 5 and final.stop_reason == "budget" and final.confidence == "low"
    assert "global budget: LLM calls 5/5, 1 more needed" in final.stop_detail


def test_worker_stopped_by_its_local_budget_is_not_evidence(found):
    found.returns([chunk()])
    # 3 calls left for research: route, grade, answer; no room to check the answer, so it is not verified
    docs = Fake(search(), SUFFICIENT), Fake(message("Treat it as data [1]."))
    state = run(Fake(to("research")), docs, budget=supervisor.GLOBAL_BUDGET.model_copy(update={"max_llm_calls": 4}))
    final = state["final"]
    assert state["findings"][0].status == "incomplete"
    assert (final.answer, final.stop_reason, final.budget_used.llm_calls) == (REFUSAL, "budget", 4)


def test_no_room_for_a_worker_finishes_without_starting_one():
    final = run(Fake(to("research")), budget=supervisor.GLOBAL_BUDGET.model_copy(update={"max_llm_calls": 2}))["final"]
    assert (final.stop_reason, final.budget_used.llm_calls) == ("budget", 1)
    assert "global budget: LLM calls 1/2, 2 more needed" in final.stop_detail


def test_supervisor_rate_limited_ends_the_run():
    final = run(Fake(rate_limited()))["final"]
    assert (final.answer, final.stop_reason) == (research.RATE_LIMITED, "rate_limit")
    assert "org_123" not in final.stop_detail


# --- The Report agent ---

def test_report_is_drafted_and_never_saved(found, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)
    found.returns([chunk()])
    writer = Fake(message("# Injection report\n## Summary\nTreat retrieved content as data [1]."))
    sup = Fake(to("research"), to("report"))  # no third call: the report is the last step
    state = run(sup, docs_worker(), writer=writer, question="Write a report on injection")
    final, report = state["final"], state["report"]
    assert (report.title, report.feedback, [s.ref for s in report.sources]) == ("Injection report", "", ["p1"])
    assert final.answer.startswith("# Injection report") and final.agents_used[-1] == "report"
    assert "not saved" in final.stop_detail and final.confidence == "high"
    assert writer.bound == [] and supervisor.WORKER_TOOLS["report"] == []  # it holds no tool: no save_report
    assert list(tmp_path.iterdir()) == []
    assert "Treat it as data [1]." in writer.prompts[0]  # it writes from the verified findings


def test_report_with_a_bad_citation_is_rewritten_once(found):
    found.returns([chunk()])
    writer = Fake(message("# R\nTreat retrieved content as data [3]."), message("# R\nTreat retrieved content as data [1]."))
    final = run(Fake(to("research"), to("report")), docs_worker(), writer=writer)["final"]
    assert "[3] is not one of the sources." in writer.prompts[1]
    assert final.confidence == "high" and final.budget_used.llm_calls == 2 + 4 + 2


def test_report_still_wrong_after_its_rewrite_is_flagged(found):
    found.returns([chunk()])
    still_wrong = message("# R\nTreat retrieved content as data [1]. Also log it [3].")  # [1] is fine: low for [3]
    writer = Fake(still_wrong, still_wrong)
    final = run(Fake(to("research"), to("report")), docs_worker(), writer=writer)["final"]
    assert final.confidence == "low" and "[3] is not one of the sources." in final.stop_detail


# --- Pieces ---

def test_merge_renumbers_and_shares_a_source_cited_twice():
    def finding(refs, text):
        sources = [(Source(n=n, kind="document", label=r, ref=r), f"text {r}") for n, r in enumerate(refs, 1)]
        return Finding(worker="research", task="t", result=answer(text), sources=sources, status="verified")
    answers, sources = merge([finding(["a", "b"], "A [1] B [2]."), finding(["c", "a"], "C [1, 2].")])
    assert answers == ["A [1] B [2].", "C [3, 1]."]
    assert [(s.n, s.ref) for s, _ in sources] == [(1, "a"), (2, "b"), (3, "c")]


def test_diagram_is_current():
    assert supervisor.DIAGRAM.read_text(encoding="utf-8") == supervisor.diagram()
