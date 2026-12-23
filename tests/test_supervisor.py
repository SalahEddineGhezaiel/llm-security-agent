"""The supervisor graph, offline: real worker graphs on the in-memory MCP server, scripted models instead of Groq.
Each role has its own fake, so a test shows who was asked what."""
import asyncio
import hashlib
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents import research, supervisor
from src.agents.critic import ClaimCheck, Review, code_checks, judge_feedback, split_claims
from src.agents.report import body, merge, without_recommendations, write_report
from src.agents.state import DocsDecision, FinalAnswer, Finding, RouteDecision, Source, initial_supervisor_state
from src.core import llm
from src.core.budgets import Budget
from src.core.config import ROOT, Settings
from src.core.mcp_client import open_tools
from src.mcp_server import server
from src.rag.generate import REFUSAL, check_citations
from src.web.search import UNAVAILABLE
from tests.conftest import page
from tests.fake_groq import FakeGroq
from tests.test_research_agent import (
    APPROVED,
    RISKS_SQL,
    SUFFICIENT,
    TOKENS,
    FakeLLM,
    approved,
    bad_request,
    chunk,
    insufficient,
    message,
    one_of_two,
    rate_limited,
    rejected,
    search,
    sql,
    too_large,
    websearch,
)


class Fake(FakeLLM):
    """Also answers the supervisor's structured RouteDecision."""

    async def ainvoke(self, messages):
        reply = await super().ainvoke(messages)
        return {"raw": message(), "parsed": reply, "parsing_error": None} if isinstance(reply, RouteDecision) else reply


def to(worker, part="", subject="LLM10", report=False):
    """No part: the worker takes the whole question. A part and its subject: copied from the question, checked by code."""
    return RouteDecision(next=worker, whole=not part, task=part, subject=subject, wants_report=report)


THREAD = {"configurable": {"thread_id": "t"}}
RECORDED = ROOT / "evals" / "recorded_cases.json"
DONE = RouteDecision(next="finish", whole=False, task="", subject="", wants_report=False)
MIXED = "What is LLM10 and which incidents are linked to it?"


REJECT = {"decision": "reject"}


def run(sup, research_llms=(), data_llms=(), writer=None, question="Q?", budget=None, decisions=(REJECT,), checkpoints=None,
        pause=False, web_llms=(), history=()):
    """research_llms / data_llms: (fast, strong) for that worker. writer: the report's strong model. decisions: the
    human's answers, one per pause, in order (a callable is called first: it can change the world between pauses).
    checkpoints: a SQLite file (default: in memory). pause: stop at the first pause, as a closed CLI would. The result
    also holds "proposals": what each pause showed."""
    roles = [sup, *(research_llms or (Fake(), Fake())), *(data_llms or (Fake(), Fake())), *(web_llms or (Fake(), Fake())),
             writer or Fake()]

    async def go(saver):
        async with (open_tools(supervisor.WORKER_TOOLS["research"], server.mcp) as docs,
                    open_tools(supervisor.WORKER_TOOLS["data"], server.mcp) as tables,
                    open_tools(supervisor.WORKER_TOOLS["web"], server.mcp) as pages):
            # each worker as build_workers makes it (its prompt, its one tool), with its own fake models
            workers = {name: research.build_graph(held, *roles[1 + 2 * i:3 + 2 * i], name=name,
                                                  **({"route_prompt": prompt} if prompt else {}))
                       for i, (name, held, prompt) in enumerate([("research", docs, None),
                                                                 ("data", tables, supervisor.DATA_PROMPT),
                                                                 ("web", pages, supervisor.WEB_PROMPT)])}
            graph = supervisor.build_graph(workers, sup, roles[7], server.mcp, saver)
            state = await graph.ainvoke(initial_supervisor_state(question, budget or supervisor.GLOBAL_BUDGET,
                                                                       history=history), THREAD)
            proposals = []
            for decision in () if pause else decisions:
                if "__interrupt__" not in state:
                    break
                proposals.append(state["__interrupt__"][0].value)
                state = await graph.ainvoke(Command(resume=decision() if callable(decision) else decision), THREAD)
            assert pause or "__interrupt__" not in state, "the run still waits for a human"
            return {**state, "proposals": proposals}

    async def with_saver():
        if not checkpoints:
            return await go(InMemorySaver(serde=supervisor.SERDE))
        async with supervisor.checkpointer(checkpoints) as saver:
            return await go(saver)
    state = asyncio.run(with_saver())
    assert not any(r.replies for r in roles), f"fewer LLM calls than scripted: {[len(r.replies) for r in roles]}"
    if pause:
        return state
    used = state["final"].budget_used
    assert used.tokens == used.llm_calls * TOKENS  # every call, the workers' too, is charged to the global budget once
    assert used.llm_calls <= used.max_llm_calls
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
    data = Fake(sql(RISKS_SQL), SUFFICIENT, approved("1.1")), Fake(message("There are ten risks [1]."))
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
    # each worker gets its copied part and subject, never the other part; the finding keeps the part
    assert "Request: What is LLM10 (subject: LLM10)" in docs[0].prompts[0] and "incidents" not in docs[0].prompts[0]
    assert "Request: which incidents are linked to it (subject: LLM10)" in data[0].prompts[0]
    assert [f.task for f in state["findings"]] == ["What is LLM10", "which incidents are linked to it"]
    assert state["fallbacks"] == [] and "fallback" not in final.stop_detail


def test_data_agent_runs_a_join_with_filter_and_aggregation(db):
    """The path only (scripted query, real server and database): a live run shows whether the model writes such a query."""
    query = ("SELECT r.id, r.name, COUNT(*) AS n FROM incidents i JOIN owasp_llm_risks r ON r.id = i.risk_id "
             "WHERE i.year = 2024 GROUP BY r.id, r.name ORDER BY n DESC, r.id")
    data = Fake(sql(query), SUFFICIENT, APPROVED), Fake(message("LLM10 Improper Output Handling has 2 incidents [1]."))
    state = run(Fake(to("data"), DONE), data_llms=data, question="How many 2024 incidents per risk?")
    final = state["final"]
    assert [(s.kind, s.ref) for s in final.sources] == [("sql", query)]
    assert state["findings"][0].status == "verified" and final.tools_used == ["query_sql"]
    writer = data[1].prompts[0]  # the seven rows of the real table reach the writer
    assert "7 rows:" in writer and "LLM10 | Improper Output Handling | 2" in writer
    assert "LLM06 | Unbounded Consumption | 1" in writer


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


@pytest.mark.parametrize("subject, found", [
    ("LLM10", True),
    ("llm10", True),  # case ignored
    ("incidents are linked", True),
    ("What is LLM10?", True),  # punctuation ignored
    ("linked incidents", False),  # not in order
    ("LLM10 incidents", False),  # not together
    ("LLM1", False),  # a whole word, not a prefix
    ("", False),
])
def test_a_subject_must_be_in_the_question_together_and_in_order(subject, found):
    assert supervisor.is_subject(subject, MIXED) == found


def test_a_subject_not_in_the_question_falls_back_to_the_whole_question_visibly(found):
    found.returns([chunk()])
    docs = docs_worker()
    state = run(Fake(to("research", "What is LLM10", subject="Improper Output Handling"), DONE), docs, question=MIXED)
    assert f"Request: {MIXED}" in docs[0].prompts[0] and state["findings"][0].task == MIXED
    assert state["fallbacks"] == [("research: the subject 'Improper Output Handling' is not in the user's words, it got "
                                  "the whole question")]


def test_a_whole_question_ignores_the_subject(found):
    found.returns([chunk()])
    docs = docs_worker()
    state = run(Fake(to("research", subject="anything"), DONE), docs, question="How to stop injection?")
    assert "Request: How to stop injection?" in docs[0].prompts[0] and "subject:" not in docs[0].prompts[0]
    assert state["fallbacks"] == []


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
    return Fake(sql(RISKS_SQL), SUFFICIENT, approved("1.1")), Fake(message("There are ten risks [1]."))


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
    (answer(stop="claims_dropped"), "partial"),  # 7.5b: what is left passed every check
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
    # Step 8: a query that still fails is a tool failure, not "found nothing"
    f = state["findings"][0]
    assert (f.status, state["final"].answer, state["final"].stop_reason) == ("failed", REFUSAL, "no_evidence")
    assert "no such column: nope" in f.detail


# --- What code overrules ---

REPORT_Q = "Write a short report on injection"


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


# --- Report runs: code fixes the order ---

REPORT = "# Injection report\n## Summary\nTreat retrieved content as data [1]."


def report_run(first, docs, data, writer=None, reviews=(APPROVED,), **kw):
    """reviews: the report judge's answers. It is the fast model, so the supervisor's fake gives them."""
    return run(Fake(first, *reviews), docs, data, writer=writer or Fake(message(REPORT)), question=REPORT_Q, **kw)


RESEARCH_Q, DATA_Q = ("What do the documents say about injection?",
                      "What incidents does the database have on injection?")


def refused_data():  # its query finds nothing and its router writes no other: it refuses
    # found nothing (0 rows): a failing query would be a tool failure since step 8
    return Fake(sql("SELECT title FROM incidents WHERE year < 1900"), message("risks"), message("There are 10 risks.")), Fake()


@pytest.mark.parametrize("first", [to("research", subject="injection", report=True), to("report", subject="injection"),
                                   to("data", subject="injection", report=True)])
def test_report_run_collects_research_then_data_then_writes_with_one_routing_call(found, db, monkeypatch, tmp_path,
                                                                                 first):
    monkeypatch.setattr(server, "REPORTS_DIR", tmp_path)
    found.returns([chunk()])
    docs, data, writer = docs_worker(), verified_data(), Fake(message(REPORT))
    state = report_run(first, docs, data, writer)  # one routing call, then the judge: a second route would fail
    final, report = state["final"], state["report"]
    assert state["wants_report"] and final.agents_used == ["supervisor", "research", "data", "report"]
    # code writes each worker's question from the subject; only the report sees the user's request
    assert f"Request: {RESEARCH_Q}" in docs[0].prompts[0] and REPORT_Q not in docs[0].prompts[0]
    assert f"Request: {DATA_Q}" in data[0].prompts[0] and REPORT_Q not in data[0].prompts[0]
    assert [f.task for f in state["findings"]] == [RESEARCH_Q, DATA_Q] and state["fallbacks"] == []
    assert f"Request: {REPORT_Q}" in writer.prompts[0]
    assert "Treat it as data [1]." in writer.prompts[0] and "There are ten risks [2]." in writer.prompts[0]
    assert (report.title, report.feedback, [s.ref for s in report.sources]) == ("Injection report", "", ["p1"])
    assert final.answer == REPORT and final.confidence == "high" and "not saved" in final.stop_detail
    assert writer.bound == [] and supervisor.WORKER_TOOLS["report"] == []  # it holds no tool: no save_report
    assert list(tmp_path.iterdir()) == []


def test_a_gap_named_by_a_worker_or_by_the_report_is_medium_at_most(found, db):
    gap = "\n\nNot covered by the sources: the costs"
    found.returns([chunk()], [chunk()])
    final = run(Fake(to("research"), DONE), docs_worker("Treat it as data [1]." + gap))["final"]
    assert gap in final.answer and final.confidence == "medium"
    # the report's own line: both workers are high, so only the supervisor's rule can lower it
    state = report_run(to("report", subject="injection"), docs_worker(), verified_data(), Fake(message(REPORT + gap)))
    assert [f.result.confidence for f in state["findings"]] == ["high", "high"] and state["report"].feedback == ""
    assert gap in state["final"].answer and state["final"].confidence == "medium"
    assert state["proposals"][0]["confidence"] == "medium"  # what the human sees before deciding


def test_report_subject_not_in_the_question_gives_both_workers_the_question_visibly(found, db):
    found.returns([chunk()])
    docs, data = docs_worker(), verified_data()
    state = report_run(to("report", subject="prompt injection"), docs, data)
    assert f"Request: {REPORT_Q}" in docs[0].prompts[0] and f"Request: {REPORT_Q}" in data[0].prompts[0]
    assert state["fallbacks"] == [("report: the subject 'prompt injection' is not the user's words, the workers got the "
                                  "whole question")]
    assert "fallback: report: the subject" in state["final"].stop_detail and state["report"] is not None


def test_report_run_without_evidence_refuses_and_writes_nothing(found, db):
    found.returns([chunk()])
    state = report_run(to("report", subject="injection"), refused_docs(), refused_data(), Fake(), reviews=())
    final = state["final"]
    assert [f.status for f in state["findings"]] == ["refused", "refused"] and state["report"] is None
    assert (final.answer, final.stop_reason, final.confidence) == (REFUSAL, "no_evidence", "low")


def test_report_run_says_which_worker_found_nothing_and_caps_confidence(found, db):
    found.returns([chunk()])
    # the judge also says the incidents are missing: coverage is code's note, not a reason to rewrite the report
    final = report_run(to("report", subject="injection"), docs_worker(), refused_data(),
                       reviews=(approved(missing="the real incidents"),))["final"]
    assert final.answer == f"{REPORT}\n\n{supervisor.NOTHING_FOUND['data']}"
    assert (final.confidence, final.stop_reason) == ("medium", None)
    assert "Could not be answered" not in final.answer  # the part would be the whole question


def not_approved_data():  # the judge rejects all 3 drafts
    return (Fake(sql(RISKS_SQL), SUFFICIENT, *[rejected()] * 3), Fake(*[message("Use regex [1].")] * 3))


def stopped_data():  # its local budget ends before its answer is checked
    return Fake(sql(RISKS_SQL), SUFFICIENT), Fake(message("There are ten risks [1]."))


@pytest.mark.parametrize("data, status", [
    (lambda: (Fake(bad_request(), bad_request()), Fake()), "failed"),
    (not_approved_data, "not_approved"),
    (stopped_data, "incomplete"),
])
def test_report_run_says_which_worker_could_not_be_verified_and_is_low(found, db, data, status):
    found.returns([chunk()])
    # data's local budget: 1 routing + 4 research used; 6 left for a stopped worker (2 kept for the report), else plenty
    calls = 1 + 4 + 3 + 4 if status == "incomplete" else 30
    state = report_run(to("report", subject="injection"), docs_worker(), data(),
                       budget=supervisor.GLOBAL_BUDGET.model_copy(update={"max_llm_calls": calls}))
    final = state["final"]
    assert state["findings"][1].status == status
    assert final.answer == f"{REPORT}\n\n{supervisor.NOT_VERIFIED['data']}" and final.confidence == "low"


def test_report_with_a_bad_citation_is_rewritten_once(found, db):
    found.returns([chunk()])
    writer = Fake(message("# R\nTreat retrieved content as data [3]."), message("# R\nTreat retrieved content as data [1]."))
    final = report_run(to("report", subject="injection"), docs_worker(), refused_data(), writer)["final"]
    assert "[3] is not one of the sources." in writer.prompts[1]  # the code checks fail: no judge call for that draft
    assert final.confidence == "medium" and final.budget_used.llm_calls == 1 + 4 + 3 + 2 + 1


def test_report_still_wrong_after_its_rewrite_is_flagged(found, db):
    found.returns([chunk()])
    still_wrong = message("# R\nTreat retrieved content as data [1]. Also log it [3].")  # [1] is fine: low for [3]
    final = report_run(to("report", subject="injection"), docs_worker(), refused_data(), Fake(still_wrong, still_wrong),
                       reviews=())["final"]
    assert final.confidence == "low" and "[3] is not one of the sources." in final.stop_detail


@pytest.mark.parametrize("report, local", [(False, 14), (True, 10)])
def test_the_report_reserve_cuts_research_and_data_only_in_a_report_run(found, db, report, local):
    found.returns([chunk()])
    budget = supervisor.GLOBAL_BUDGET.model_copy(update={"max_llm_calls": 15})
    if report:  # 1 routing call: 14 left, 4 kept for the report
        state = report_run(to("report", subject="injection"), docs_worker(), refused_data(), budget=budget)
    else:
        state = run(Fake(to("research"), DONE), docs_worker(), budget=budget)
    assert state["findings"][0].result.budget_used.max_llm_calls == local
    assert (state["report"] is not None) == report


def test_report_worst_case_both_workers_spend_their_whole_budget_and_the_report_is_still_judged_twice(found, db):
    found.returns([chunk("p1")], [chunk("p2")], [chunk("p3")])  # new evidence each time, so every round is graded
    docs = (Fake(search(), insufficient(), message("again"), search(), insufficient(), message("again"), search(),
                 SUFFICIENT, rejected(), rejected(), APPROVED), Fake(*[message("Use regex [1].")] * 3))  # 14 calls
    # data gets 30 - 1 - 14 - 4 = 11 calls and spends them until its budget stops it (10 + no room for a rewrite)
    data = (Fake(sql("SELECT id FROM owasp_llm_risks"), insufficient(), message("again"),
                 sql("SELECT name FROM owasp_llm_risks"), insufficient(), message("again"), sql(RISKS_SQL),
                 SUFFICIENT, rejected()), Fake(message("Use regex [1].")))
    draft = message("# R\nTreat retrieved content as data [1].")
    writer = Fake(draft, draft)  # draft, judge (rejects), rewrite, judge (approves): all 4 kept calls
    state = report_run(to("report", subject="injection"), docs, data, writer, reviews=(rejected(), APPROVED))
    research_used, data_used = (f.result.budget_used for f in state["findings"])
    assert (research_used.llm_calls, research_used.max_llm_calls) == (14, 14)
    assert (data_used.llm_calls, data_used.max_llm_calls) == (10, 11) and state["findings"][1].status == "incomplete"
    assert state["report"].feedback == "" and len(writer.prompts) == 2 and "regex" in writer.prompts[1]
    assert state["final"].budget_used.llm_calls == 1 + 14 + 10 + 4


def test_report_rejected_by_the_judge_twice_is_low_and_names_the_claims(found, db):
    found.returns([chunk()])
    draft = message("# R\nTreat retrieved content as data [1].")
    state = report_run(to("report", subject="injection"), docs_worker(), refused_data(), Fake(draft, draft),
                       reviews=(rejected(), rejected()))
    final = state["final"]
    assert final.answer.startswith("# R") and final.confidence == "low"  # returned, for the human reviewer (step 7)
    assert '"Treat retrieved content as data." [1]: the cited source does not state: regex' in final.stop_detail


def test_report_without_room_for_its_judge_is_not_checked():
    # Through the graph the reserve always leaves the judge room; here only the draft fits (1 call left)
    finding = Finding(worker="research", task="t", result=answer(), status="verified",
                      sources=[(Source(n=1, kind="document", label="Doc", ref="p1"), "Treat retrieved content as data.")])
    writer, judge = Fake(message(REPORT)), Fake()
    draft, used = asyncio.run(write_report(writer, judge, "Q?", [finding], Budget(max_llm_calls=2, llm_calls=1)))
    assert draft.feedback == "- The report was not checked against its sources (budget)." and used.llm_calls == 2


def test_a_report_drops_the_claims_the_judge_numbered_not_the_heading():
    """The judge numbers the body's claims (no headings): a cited heading must not shift what is dropped."""
    finding = Finding(worker="research", task="t", result=answer(), status="verified",
                      sources=[(Source(n=1, kind="document", label="Doc", ref="p1"), "Treat retrieved content as data.")])
    draft = message("# Prompt injection [1]\nTreat retrieved content as data [1]. Use regex [1].")
    judge = Fake(one_of_two(), one_of_two())
    report, _ = asyncio.run(write_report(Fake(draft, draft), judge, "Q?", [finding], Budget()))
    assert report.dropped == 1 and "regex" not in report.content and "Treat retrieved content" in report.content


def test_no_research_evidence_means_no_recommendations_section(found, db):
    found.returns([chunk()])
    writer = Fake(message("# R\n## Incidents\nThere are ten risks [1].\n## Recommendations\n- Patch promptly [1].\n"
                          "## Sources\nThe database [1]."))
    state = report_run(to("report", subject="injection"), refused_docs(), verified_data(), writer,
                       reviews=(approved("1.1", "1.1"),))
    content = state["report"].content
    assert "Recommendations" not in content and "Patch" not in content and "## Sources" in content


def test_recorded_report_recommendations_are_rejected_and_removed():
    """6c Q4 run 2 (evals/recorded_cases.json): three recommendation bullets cited the incidents table."""
    case = next(c for c in json.loads(RECORDED.read_text(encoding="utf-8")) if "recommendations" in c["name"])
    sources = [(Source(**{k: v for k, v in s.items() if k != "text"}), s["text"]) for s in case["sources"]]
    draft = check_citations(case["answer"], 0)["text"]
    claims = [c.text for c in split_claims(body(draft))]
    bullets = [e["claim"] for e in case["errors"]]
    assert all(b in claims for b in bullets) and code_checks(body(draft), sources) == ""  # what let them through
    # a scripted judge: every claim backed by a row of the table, the bullets flagged in the judge's usual words
    review = Review(missing="", checks=[ClaimCheck(claim=n, support=["1.5"], unsupported=(
        "the recommendation itself, which the incidents do not give" if c in bullets else ""))
        for n, c in enumerate(claims, 1)])
    feedback = judge_feedback(review, body(draft), sources)
    assert all(f'"{b}" [1]: the cited source does not state' in feedback for b in bullets)
    kept = without_recommendations(draft)
    assert not any(b[:30] in kept for b in bullets) and "## Information Disclosure" in kept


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


# --- The web worker (step 8) ---

NEWS = "What are the latest prompt injection attacks reported in the news?"
DOWN = f"{UNAVAILABLE} Tavily credits or plan limit used up"


def web_worker(answer="Attackers hid instructions in a shared document [1]."):
    return Fake(websearch(), SUFFICIENT, APPROVED), Fake(message(answer))


def test_web_question_cites_the_page_url(web):
    web.returns([page()])
    web_llms = web_worker()
    state = run(Fake(to("web"), DONE), web_llms=web_llms, question=NEWS)
    final = state["final"]
    assert [(s.kind, s.ref) for s in final.sources] == [("web", "https://news.test/a")]
    assert (final.agents_used, final.tools_used) == (["supervisor", "web"], ["web_search"])
    assert state["findings"][0].status == "verified" and final.confidence == "high"
    assert web_llms[0].bound == [{"web_search"}] and "You are the web agent" in web_llms[0].prompts[0]


def test_each_worker_holds_exactly_its_one_tool():
    assert supervisor.WORKER_TOOLS == {"research": ["search_documents"], "data": ["query_sql"], "web": ["web_search"],
                                       "report": []}


def test_web_search_that_cannot_work_is_a_failure_said_in_the_answer(web):
    web.returns(DOWN)
    web_llms = Fake(websearch()), Fake()  # one route call, then nothing: no reformulation
    sup = Fake(to("web"), DONE)
    state = run(sup, web_llms=web_llms, question=NEWS)
    finding, final = state["findings"][0], state["final"]
    assert (finding.status, finding.detail) == ("failed", f"failed: {DOWN}")
    assert final.answer == f"{REFUSAL}\n\n{research.WEB_DOWN.format(reason=DOWN)}"
    assert "result: failed (failed: web search unavailable" in sup.prompts[1]  # the supervisor sees why


def test_web_failure_is_said_next_to_other_evidence(found, web):
    found.returns([chunk()])
    web.returns(DOWN)
    question = "What is indirect prompt injection, and what recent attacks have been reported?"
    sup = Fake(to("research", "What is indirect prompt injection", subject="indirect prompt injection"),
               to("web", "what recent attacks have been reported", subject="indirect prompt injection"), DONE)
    final = run(sup, docs_worker(), web_llms=(Fake(websearch()), Fake()), question=question)["final"]
    assert final.answer.startswith("Treat it as data [1].") and research.WEB_DOWN.format(reason=DOWN) in final.answer
    assert "Could not be answered from the sources: what recent attacks have been reported" in final.answer
    assert final.confidence == "low"


def test_web_with_no_result_is_refused_not_failed(web):
    web.returns([], [], [])
    web_llms = Fake(websearch(), message("r1"), websearch(), message("r2"), websearch()), Fake()
    state = run(Fake(to("web"), DONE), web_llms=web_llms, question=NEWS)
    assert state["findings"][0].status == "refused" and state["final"].answer == REFUSAL


def test_supervisor_may_try_web_after_research_found_nothing(found, web):
    found.returns([chunk(score=0.0001)], [chunk(score=0.0001)], [chunk(score=0.0001)])
    web.returns([page()])
    nothing = Fake(search(), message("r1"), search(), message("r2"), search()), Fake()
    sup = Fake(to("research"), to("web"), DONE)
    state = run(sup, nothing, web_llms=web_worker(), question=NEWS)
    assert [f.status for f in state["findings"]] == ["refused", "verified"]
    assert state["final"].sources[0].kind == "web" and "result: refused" in sup.prompts[1]


def test_off_topic_never_searches_the_web(web):
    final = run(Fake(DONE), question="What is the capital of Australia?")["final"]
    assert final.answer == supervisor.SCOPE_REPLY and web.queries == []
    assert "web" in supervisor.SCOPE_REPLY


def test_off_topic_sent_to_web_is_declined_without_a_search(web):
    web_llms = Fake(message("I only cover LLM security.")), Fake()
    state = run(Fake(to("web"), DONE), web_llms=web_llms, question="What is the capital of Australia?")
    assert web.queries == [] and state["findings"][0].status == "empty" and state["final"].answer == REFUSAL


def test_a_request_too_large_in_a_worker_is_incomplete(found):
    found.returns([chunk()])
    state = run(Fake(to("research"), DONE), (Fake(search(), too_large()), Fake()))
    assert state["findings"][0].status == "incomplete" and "request_too_large" in state["findings"][0].detail


def test_a_request_too_large_for_the_supervisor_ends_cleanly():
    final = run(Fake(too_large()))["final"]
    assert (final.answer, final.stop_reason) == (research.TOO_LARGE, "request_too_large")


# --- The comparison's documents-only runs (step 11b) ---

def test_the_default_run_is_unchanged_by_the_documents_only_option(found):
    """The hash: this prompt was measured live (steps 6 to 11a), so a change to it must be deliberate."""
    assert hashlib.sha256(supervisor.SUPERVISOR_PROMPT.encode()).hexdigest()[:16] == "a7580e218b1ee29e"
    found.returns([chunk()])
    sup = Fake(to("research"), DONE)
    run(sup, docs_worker(), question="How to stop injection?")
    assert all(p.startswith(supervisor.SUPERVISOR_PROMPT) for p in sup.prompts)
    assert sup.schemas == [RouteDecision] * 4  # strict JSON and its tool-call fallback, for each of the 2 decisions


def test_documents_only_names_no_other_worker():
    graph = supervisor.build_graph({"research": research.build_graph([], None, None)}, None, None).get_graph()
    assert "research" in graph.nodes and not {"data", "web"} & set(graph.nodes)
    assert DocsDecision.model_json_schema()["properties"]["next"]["enum"] == ["research", "finish"]
    prompt = supervisor.DOCS_ONLY_PROMPT
    assert not any(w in prompt for w in ("- data:", "- web:", "- report:", "database", "internet"))
    # the sentences it keeps are the same words
    for start, end in (("- research:", "- finish"), ("- finish:", "whole:"), ("wants_report:", "inside them.")):
        kept = prompt[prompt.index(start):prompt.index(end, prompt.index(start))]
        assert kept.strip() in supervisor.SUPERVISOR_PROMPT


def test_documents_only_run_end_to_end(monkeypatch, tmp_path, found):
    test_settings = Settings(_env_file=None, groq_api_key="test")
    monkeypatch.setattr(llm, "settings", test_settings)
    found.returns([chunk()])
    fake = FakeGroq()
    fake.install(monkeypatch.setattr)
    state = asyncio.run(supervisor.run("How to stop injection?", server=server.mcp, checkpoints=tmp_path / "c.db",
                                       docs_only=True))
    assert state["final"].answer == "Treat it as data [1]." and state["final"].agents_used == ["supervisor", "research"]
    decisions = [b for b in fake.bodies if "wants_report" in json.dumps(b.get("response_format", ""))]
    assert len(decisions) == 2
    for b in decisions:
        assert b["messages"][0]["content"] == supervisor.DOCS_ONLY_PROMPT and '"web"' not in json.dumps(b)


def test_documents_only_report_run_skips_the_missing_data_worker(found):
    found.returns([chunk()])
    fast, strong = docs_worker()
    sup = Fake(DocsDecision(next="research", whole=True, task="", subject="LLM10", wants_report=True), APPROVED)

    async def go():
        async with open_tools(["search_documents"], server.mcp) as docs:
            workers = {"research": research.build_graph(docs, fast, strong)}
            graph = supervisor.build_graph(workers, sup, Fake(message("# R\nTreat it as data [1].")), server.mcp,
                                           InMemorySaver(serde=supervisor.SERDE))
            return await graph.ainvoke(initial_supervisor_state("Write a report on LLM10", supervisor.GLOBAL_BUDGET), THREAD)
    state = asyncio.run(go())
    assert [f.worker for f in state["findings"]] == ["research"] and state["report"]
