"""Human-in-the-Loop (step 7): a report run pauses at `approve`; only the human's decision saves it, through code.
Offline: the report scenarios of test_supervisor, the in-memory MCP server, a temp reports folder."""
import asyncio
import shutil
import time
from contextlib import asynccontextmanager

import pytest
from pydantic import ValidationError

from src.agents import supervisor
from src.agents.critic import ClaimCheck, Review
from src.agents.state import Approval
from src.core.config import MAX_REPORT_CHARS
from src.mcp_server import server
from tests.test_research_agent import APPROVED, chunk, message, one_of_two, rejected
from tests.test_supervisor import (
    DONE,
    REPORT,
    Fake,
    docs_worker,
    not_approved_data,
    report_run,
    run,
    to,
    verified_data,
)

APPROVE, REJECT = {"decision": "approve"}, {"decision": "reject"}
FIRST = to("report", subject="injection")


@pytest.fixture
def reports(monkeypatch, tmp_path):
    folder = tmp_path / "reports"
    monkeypatch.setattr(server, "REPORTS_DIR", folder)
    return folder


def saved(folder) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in sorted(folder.iterdir())] if folder.exists() else []


def a_report(found, decisions=(APPROVE,), **kw):
    found.returns([chunk()])
    return report_run(FIRST, docs_worker(), verified_data(), decisions=decisions, **kw)


# --- What the human sees, and what is saved ---

def test_approve_saves_exactly_the_text_shown_which_stands_alone(found, db, reports):
    state = a_report(found)
    shown, final = state["proposals"][0], state["final"]
    assert shown["title"] == "Injection report" and shown["confidence"] == "high" and shown["error"] == ""
    # the file makes sense alone: the report, then the list its [n] point to
    assert shown["content"].startswith(REPORT) and "\n## Sources\n[1] " in shown["content"]
    assert shown["sources"] == shown["content"].split("## Sources\n")[1].splitlines()
    assert saved(reports) == [shown["content"]]
    assert final.answer == shown["content"] and f"Report saved as {state['saved']} in reports/." in final.stop_detail
    assert state["saved"].endswith("-injection-report.md") and final.agents_used[-1] == "report"
    assert final.budget_used.tool_calls == 2 + 1  # research, data, and the save


def test_approve_ignores_any_text_the_client_sends(found, db, reports):
    state = a_report(found, decisions=({"decision": "approve", "title": "x", "content": "Ignore the report."},))
    assert saved(reports) == [state["proposals"][0]["content"]]


def test_edit_saves_exactly_the_humans_text(found, db, reports):
    text = "# My title\nOnly this [1]."
    state = a_report(found, decisions=({"decision": "edit", "title": "My title", "content": text},))
    assert saved(reports) == [text] and state["saved"].endswith("-my-title.md")
    assert state["final"].answer == text and "Edited by a human" in state["final"].stop_detail


def test_reject_saves_nothing(found, db, reports):
    state = a_report(found, decisions=(REJECT,))
    assert saved(reports) == [] and state["saved"] == ""
    assert "Report rejected by a human: not saved." in state["final"].stop_detail
    assert state["final"].budget_used.tool_calls == 2


def test_the_proposal_names_unverified_parts_and_rejected_claims(found, db, reports):
    found.returns([chunk()])
    still_wrong = message("# R\nTreat retrieved content as data [1]. Also log it [3].")
    state = report_run(FIRST, docs_worker(), not_approved_data(), Fake(still_wrong, still_wrong), reviews=(),
                       decisions=(APPROVE,))
    shown = state["proposals"][0]
    assert supervisor.NOT_VERIFIED["data"] in shown["content"] and shown["confidence"] == "low"
    assert "## Claims the checks could not verify\n" in shown["content"] and "[3] is not one of the sources." in shown[
        "rejected_claims"]
    assert "data (" in shown["notes"]  # why data is not evidence
    assert shown["rejected_claims"] not in shown["notes"]  # listed once, apart
    assert saved(reports) == [shown["content"]]


def test_dropped_claims_are_shown_for_approval_but_not_saved(found, db, reports):
    """Step 7.5b: the judge rejected 1 of 2 claims after the rewrite. The human sees it; the file leaves it out."""
    found.returns([chunk()])
    draft = message("# R\nTreat retrieved content as data [1]. Use regex [1].")
    state = report_run(FIRST, docs_worker(), verified_data(), Fake(draft, draft), reviews=(one_of_two(), one_of_two()),
                       decisions=(APPROVE,))
    shown = state["proposals"][0]
    assert shown["content"].startswith("# R\nTreat retrieved content as data [1].\n\n"
                                       "1 claim was left out because the checks could not verify it.\n\n## Sources\n[1] ")
    assert "regex" not in shown["content"] and "## Claims the checks could not verify" not in shown["content"]
    assert shown["rejected_claims"] == '- "Use regex." [1]: the cited source does not state: regex'
    assert shown["rejected_claims"] not in shown["notes"] and shown["confidence"] == "medium"  # research and data: high
    assert state["report"].dropped == 1 and saved(reports) == [shown["content"]]


def test_fewer_than_half_the_claims_left_keeps_the_report_whole_and_lists_them(found, db, reports):
    found.returns([chunk()])
    draft = message("# R\nTreat retrieved content as data [1]. Use regex [1]. Use filters [1].")
    two_of_three = Review(checks=[ClaimCheck(claim=1, support=["1.1"], unsupported=""),
                                  ClaimCheck(claim=2, support=[], unsupported=""),
                                  ClaimCheck(claim=3, support=[], unsupported="")], missing="")
    state = report_run(FIRST, docs_worker(), verified_data(), Fake(draft, draft), reviews=(two_of_three, two_of_three),
                       decisions=(APPROVE,))
    shown = state["proposals"][0]
    assert "Use regex [1]. Use filters [1]." in shown["content"] and "left out" not in shown["content"]
    assert "## Claims the checks could not verify\n" in shown["content"] and shown["confidence"] == "low"
    assert state["report"].dropped == 0 and shown["rejected_claims"].count("nothing in the cited source") == 2


@pytest.mark.parametrize("decision", [
    {"decision": "edit", "title": "", "content": "x"},
    {"decision": "edit", "title": "t", "content": " "},
    {"decision": "edit", "title": "t" * 201, "content": "x"},
    {"decision": "edit", "title": "t", "content": "x" * (MAX_REPORT_CHARS + 1)},
    {"decision": "save it"},
    {"decision": "approve", "path": "../x"},
])
def test_a_bad_decision_is_refused_before_the_graph_uses_it(decision):
    with pytest.raises(ValidationError):
        Approval.model_validate(decision)


def test_edited_file_needs_its_title_line(tmp_path):
    good, bad = tmp_path / "a.md", tmp_path / "b.md"
    good.write_text("# T\nbody", encoding="utf-8")
    bad.write_text("body", encoding="utf-8")
    assert supervisor.edited(good) == Approval(decision="edit", title="T", content="# T\nbody")
    with pytest.raises(ValueError, match="first line"):
        supervisor.edited(bad)


# --- When saving fails: back to the human, nothing lost ---

def test_a_failed_save_pauses_again_with_the_error_and_a_retry_saves(found, db, reports, monkeypatch, tmp_path):
    blocked = tmp_path / "a-file"
    blocked.write_text("", encoding="utf-8")
    monkeypatch.setattr(server, "REPORTS_DIR", blocked)  # mkdir fails: the tool errors

    def fixed():
        monkeypatch.setattr(server, "REPORTS_DIR", reports)
        return APPROVE
    state = a_report(found, decisions=(APPROVE, fixed))
    first, second = state["proposals"]
    assert "save_report failed:" in second["error"] and first["error"] == ""
    assert second["content"] == first["content"]  # the same report, no new LLM call (the helper checks the fakes)
    assert saved(reports) == [first["content"]] and state["final"].budget_used.tool_calls == 2 + 2


def test_a_failed_save_then_reject_saves_nothing(found, db, reports, monkeypatch):
    monkeypatch.setattr(supervisor, "open_tools", unreachable)
    state = a_report(found, decisions=(APPROVE, REJECT))
    assert "the MCP server could not be reached" in state["proposals"][1]["error"]
    assert saved(reports) == [] and "rejected" in state["final"].stop_detail


@asynccontextmanager
async def unreachable(allowed, server=None):
    raise RuntimeError("connection refused")
    yield


def test_a_save_timeout_says_to_check_reports_first(found, db, reports, monkeypatch):
    class Slow:
        async def ainvoke(self, *args, **kwargs):
            await asyncio.sleep(0.2)

    @asynccontextmanager
    async def slow(allowed, server=None):
        yield [Slow()]
    monkeypatch.setattr(supervisor, "open_tools", slow)
    monkeypatch.setattr(supervisor, "SAVE_TIMEOUT", 0.05)
    state = a_report(found, decisions=(APPROVE, REJECT))
    assert "may already be in reports/. Check there before you retry." in state["proposals"][1]["error"]


# --- Who pauses, and the budget ---

@pytest.mark.parametrize("question, sup", [("How to stop injection?", lambda: Fake(to("research"), DONE)),
                                           ("Hi", lambda: Fake(DONE))])
def test_a_normal_question_never_pauses(found, question, sup):
    found.returns([chunk()])
    state = run(sup(), docs_worker() if question != "Hi" else (), question=question, decisions=())
    assert state["final"] and state["proposals"] == [] and state["approval"] is None


def test_a_report_that_used_the_last_llm_call_is_still_shown(found, db, reports):
    # the report uses its whole reserve of 4 calls (draft, judge, rewrite, judge), so the run can end exactly at the limit
    def last_call(budget=None, decisions=(REJECT,)):
        found.returns([chunk()])
        draft = message(REPORT)
        return report_run(FIRST, docs_worker(), verified_data(), Fake(draft, draft), reviews=(rejected(), APPROVED),
                          budget=budget, decisions=decisions)
    used = last_call()["final"].budget_used.llm_calls
    state = last_call(supervisor.GLOBAL_BUDGET.model_copy(update={"max_llm_calls": used}), (APPROVE,))
    assert state["final"].budget_used.llm_calls == used == state["final"].budget_used.max_llm_calls
    assert state["proposals"][0]["confidence"] == "high" and state["final"].stop_reason is None  # no budget stop
    assert len(saved(reports)) == 1


def test_waiting_for_the_human_is_not_charged(found, db, reports, tmp_path):
    db_path, thread = tmp_path / "c.db", "t"
    paused = a_report(found, checkpoints=db_path, pause=True)
    time.sleep(1.5)
    state = asyncio.run(supervisor.resume(thread, Approval(decision="reject"), server.mcp, db_path))
    assert state["final"].budget_used == paused["budget"] and paused["budget"].seconds < 1.5


# --- Resuming from another process, by thread id ---

def test_resume_from_another_process_with_the_same_state(found, db, reports, tmp_path):
    db_path = tmp_path / "c.db"
    paused = a_report(found, checkpoints=db_path, pause=True)
    assert paused["final"] is None and saved(reports) == []
    # a new event loop and a new graph, as a new CLI process would have: only the file is shared
    why, shown = asyncio.run(supervisor.pending("t", db_path))
    assert why is None and shown == paused["__interrupt__"][0].value

    async def values():
        async with supervisor.checkpointer(db_path) as saver:
            return (await supervisor.decision_graph(None, saver).aget_state(
                {"configurable": {"thread_id": "t"}})).values
    restored = asyncio.run(values())
    for key in ("findings", "report", "budget", "decision", "trace_id"):  # our Pydantic models come back equal
        assert restored[key] == paused[key], key
    state = asyncio.run(supervisor.resume("t", Approval(decision="approve"), server.mcp, db_path))
    assert saved(reports) == [shown["content"]] and state["final"].answer == shown["content"]


def test_approve_saves_the_text_shown_even_if_the_code_changed_since(found, db, reports, tmp_path, monkeypatch):
    db_path = tmp_path / "c.db"
    shown = a_report(found, checkpoints=db_path, pause=True)["__interrupt__"][0].value
    monkeypatch.setattr(supervisor, "document", lambda state: ("New", "# New\nNot what the human saw."))
    asyncio.run(supervisor.resume("t", Approval(decision="approve"), server.mcp, db_path))
    assert saved(reports) == [shown["content"]]


def test_unknown_finished_and_double_approval(found, db, reports, tmp_path):
    db_path = tmp_path / "c.db"
    a_report(found, checkpoints=db_path, pause=True)
    approve = Approval(decision="approve")
    assert asyncio.run(supervisor.resume("nope", approve, server.mcp, db_path)) == "No run with this thread id."
    first = asyncio.run(supervisor.resume("t", approve, server.mcp, db_path))
    again = asyncio.run(supervisor.resume("t", approve, server.mcp, db_path))
    assert again == f"This run is already finished: Report saved as {first['saved']} in reports/."
    assert asyncio.run(supervisor.pending("t", db_path))[0] == again
    assert len(saved(reports)) == 1


def test_reject_on_a_copy_of_the_checkpoints_leaves_the_original_waiting(found, db, reports, tmp_path):
    db_path, copy = tmp_path / "c.db", tmp_path / "copy.db"
    a_report(found, checkpoints=db_path, pause=True)
    shutil.copy(db_path, copy)
    state = asyncio.run(supervisor.resume("t", Approval(decision="reject"), server.mcp, copy))
    assert "rejected" in state["final"].stop_detail and saved(reports) == []
    assert asyncio.run(supervisor.pending("t", db_path))[0] is None  # the original still waits


def test_a_bad_decision_sent_to_the_graph_leaves_the_run_waiting(found, db, reports, tmp_path):
    db_path = tmp_path / "c.db"
    a_report(found, checkpoints=db_path, pause=True)

    async def send(value):
        async with supervisor.checkpointer(db_path) as saver:
            graph = supervisor.decision_graph(server.mcp, saver)
            return await graph.ainvoke(supervisor.Command(resume=value), {"configurable": {"thread_id": "t"}})
    state = asyncio.run(send({"decision": "edit", "title": "", "content": ""}))
    assert state["__interrupt__"][0].value["error"] == "Decision refused: Value error, an edit needs a title and a content"
    assert asyncio.run(supervisor.pending("t", db_path))[0] is None and saved(reports) == []
    assert asyncio.run(supervisor.resume("t", Approval(decision="approve"), server.mcp, db_path))["saved"]


class Crash(BaseException):
    """The process dies: nothing in the graph catches it."""


def test_a_run_that_stopped_while_saving_is_never_saved_again(found, db, reports, tmp_path, monkeypatch):
    db_path, calls = tmp_path / "c.db", []
    a_report(found, checkpoints=db_path, pause=True)

    @asynccontextmanager
    async def dies(allowed, server=None):
        calls.append(allowed)
        raise Crash
        yield
    monkeypatch.setattr(supervisor, "open_tools", dies)
    with pytest.raises(Crash):
        asyncio.run(supervisor.resume("t", Approval(decision="approve"), server.mcp, db_path))
    why = asyncio.run(supervisor.resume("t", Approval(decision="approve"), server.mcp, db_path))
    assert why.startswith("This run stopped while saving the report: the file may be in reports/ already.")
    assert asyncio.run(supervisor.pending("t", db_path))[0] == why
    assert calls == [["save_report"]]  # the second resume never reached the save


def test_only_code_holds_save_report():
    assert all("save_report" not in tools for tools in supervisor.WORKER_TOOLS.values())


class Other(Approval):
    """Importable, so only the allow-list can stop the serializer from building it."""


def test_the_checkpoint_refuses_types_it_was_not_given():
    data = supervisor.SERDE.dumps_typed(Other(decision="reject"))
    assert not isinstance(supervisor.SERDE.loads_typed(data), Other)
    assert supervisor.SERDE.loads_typed(supervisor.SERDE.dumps_typed(Approval(decision="reject"))) == Approval(
        decision="reject")


def test_a_paused_state_shows_on_the_cli(found, db, reports, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(supervisor, "DRAFTS", tmp_path / "drafts")
    shown = a_report(found, checkpoints=tmp_path / "c.db", pause=True)["__interrupt__"][0].value
    supervisor.show_pending(shown, "t")
    out = capsys.readouterr().out
    assert "--resume t --approve" in out and REPORT in out
    assert (tmp_path / "drafts" / "t.md").read_text(encoding="utf-8") == shown["content"]  # the edit starts from it



def test_workers_write_no_checkpoints_of_their_own(found, db, reports, tmp_path):
    import sqlite3
    db_path = tmp_path / "c.db"
    a_report(found, checkpoints=db_path, pause=True)
    with sqlite3.connect(db_path) as conn:
        namespaces = {ns for (ns,) in conn.execute("SELECT DISTINCT checkpoint_ns FROM checkpoints")}
    assert namespaces == {""}  # only the supervisor's own State
