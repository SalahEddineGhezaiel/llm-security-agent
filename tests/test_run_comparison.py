"""The step 11b runner, offline: the 3 real systems on the fake Groq and the in-memory MCP server."""
import json
import socket
import subprocess
from contextlib import contextmanager
from datetime import timedelta

import groq
import httpx
import pytest

from evals import run_comparison as rc
from src.agents.state import Attempt, FinalAnswer, Finding, initial_supervisor_state
from src.core import llm
from src.core.budgets import Budget
from src.core.config import Settings
from src.data.query import QueryResult
from src.mcp_server import server
from src.rag import config, generate, pipeline
from src.web.search import UNAVAILABLE
from tests.conftest import page
from tests.fake_groq import DAILY, FAST, PER_MINUTE, STRONG, FakeGroq
from tests.test_research_agent import chunk

D01 = {s: rc.Run("full", "d01", s) for s in rc.SYSTEMS}
PLENTY = {FAST: 100, STRONG: 100}


@pytest.fixture(autouse=True)
def runs(monkeypatch, tmp_path):
    """Nothing is written to the real results, and no test calls git or waits a minute."""
    monkeypatch.setattr(rc, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(rc, "CHECKPOINTS", tmp_path / "checkpoints.db")
    monkeypatch.setattr(rc, "SERVER", server.mcp)
    monkeypatch.setattr(rc, "git_state", lambda: {"git_commit": "abc", "git_dirty": False})
    monkeypatch.setattr(rc, "PAUSE_S", 0)
    monkeypatch.setattr(config, "USE_CACHE", False)
    return tmp_path / "runs"


@pytest.fixture
def groq_with(monkeypatch, found):
    """The fake Groq behind the agents (async) and classic RAG (sync), and one passage for every search."""
    monkeypatch.setattr(llm, "settings", Settings(_env_file=None, groq_api_key="test"))
    found.returns(*[[chunk()]] * 4)
    parents = [{**chunk().model_dump(), "id": f"p{n}", "text": f"text {n}", "child_ids": []} for n in (1, 2)]
    monkeypatch.setattr(pipeline, "retrieve", lambda q: (parents, [], {}))

    def install(**limits):
        fake = FakeGroq(**limits)
        fake.install(monkeypatch.setattr)
        client = groq.Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(fake.answer)))
        monkeypatch.setattr(generate, "_client", lambda api_key=None: client)
        return fake
    return install


def saved(run):
    return json.loads(run.path.read_text(encoding="utf-8"))


# --- Measuring ---

@pytest.mark.parametrize("system, fast, strong", [("classic", 0, 1), ("single", 3, 1), ("supervisor", 5, 1)])
def test_a_run_is_saved_with_its_calls_and_tokens(groq_with, system, fast, strong):
    fake, left = groq_with(), dict(PLENTY)
    assert rc.attempt(D01[system], left) == ""
    r = saved(D01[system])
    assert (fake.asked.count(FAST), fake.asked.count(STRONG)) == (fast, strong)
    assert r["usage"] == {m: {"calls": n, "input_tokens": 9 * n, "output_tokens": n} for m, n in ((FAST, fast), (STRONG, strong))}
    assert (r["id"], r["system"], r["config"], r["answer"], r["cited"]) == ("d01", system, "full", "Treat it as data [1].", [1])
    assert r["http_errors"] == {"429": 0, "400": 0} and r["rate_limit_wait_s"] == 0
    assert r["execution_s"] >= 0  # a fake run can take under 5 ms, saved as 0.0
    if system == "classic":  # both parents were sent to the model, one is cited
        assert [(s["n"], s["ref"], s["text"]) for s in r["sources"]] == [(1, "p1", "text 1"), (2, "p2", "text 2")]
        assert (r["agents_used"], r["tools_used"], r["confidence"]) == ([], [], None)
    else:
        assert r["budget_used"]["llm_calls"] == fast + strong  # the agents' own count agrees
        assert r["sources"][0]["text"] == "Treat retrieved content as data."
        assert [c["tool"] for c in r["tool_calls"]] == ["search_documents"]
    assert left[STRONG] == 42  # read from the answer's headers
    line = rc.read_log()[0]
    assert (line["run"], line["saved"], line["tokens"][FAST]) == (f"full/d01-{system}", True, 10 * fast)
    assert not list(rc.RUNS.glob("**/*.tmp"))


def test_a_classic_refusal_before_the_model_has_no_source_and_no_call(groq_with, monkeypatch):
    fake = groq_with()
    monkeypatch.setattr(pipeline, "retrieve", lambda q: ([{**chunk(score=0.00001).model_dump(), "child_ids": []}], [], {}))
    assert rc.attempt(D01["classic"], {}) == ""
    r = saved(D01["classic"])
    assert (r["answer"], r["stop_reason"], r["sources"], fake.asked) == (generate.REFUSAL, "low_score", [], [])


def test_malformed_output_is_counted_even_where_the_agents_budget_misses_it(groq_with):
    """A 400, then the tool-call fallback answers with the wrong tool (paid for, but unusable), then a good answer."""
    groq_with(malformed=1)
    assert rc.attempt(D01["single"], dict(PLENTY)) == ""
    r, line = saved(D01["single"]), rc.read_log()[0]
    assert r["http_errors"]["400"] == 1 and r["usage"][FAST]["calls"] == 4 and line["requests"][FAST] == 5
    assert r["budget_used"]["llm_calls"] == 4  # 3 fast + 1 strong: the unusable answer is not in it


@pytest.mark.parametrize("system, limits", [("classic", {"strong": [PER_MINUTE]}), ("single", {"fast": [PER_MINUTE]})])
def test_the_wait_after_a_429_is_measured_for_both_clients(groq_with, system, limits):
    groq_with(**limits)
    assert rc.attempt(D01[system], dict(PLENTY)) == ""
    r = saved(D01[system])
    assert 1 <= r["rate_limit_wait_s"] < 2 and r["http_errors"]["429"] == 1
    if system == "single":
        assert r["rate_limit_wait_s"] == pytest.approx(r["budget_used"]["rate_limit_wait_s"], abs=0.2)
    assert sum(rc.read_log()[0]["requests"].values()) == r["usage"][FAST]["calls"] + r["usage"][STRONG]["calls"]


def test_a_fallback_answer_is_counted_on_the_model_that_gave_it(groq_with):
    groq_with(fast=DAILY)
    assert rc.attempt(D01["single"], dict(PLENTY)) == ""
    r = saved(D01["single"])
    assert (r["usage"][FAST]["calls"], r["usage"][STRONG]["calls"], r["fallback_calls"]) == (0, 4, 3)


def test_documents_only_runs_offer_only_the_documents(groq_with):
    fake = groq_with()
    for system in ("single", "supervisor"):
        assert rc.attempt(rc.Run("docs_only", "d01", system), dict(PLENTY)) == ""
    offered = [t["function"]["name"] for b in fake.bodies for t in b.get("tools", [])]
    assert set(offered) == {"search_documents"}
    assert set(rc.research.TOOLS) == {"search_documents", "query_sql", "web_search"}  # restored


# --- What is saved, what is run again ---

def final(stop_reason=None, sources=(), answer="A [1]."):
    return FinalAnswer(answer=answer, sources=list(sources), agents_used=[], tools_used=[], confidence="low",
                       budget_used=Budget(), stop_reason=stop_reason)


def finding(stop_reason=None, sources=(), **kw):
    return Finding(worker="research", task="t", status="verified", **{
        "result": final(stop_reason, [s for s, _ in sources]), "sources": list(sources), **kw})


def supervisor_returns(monkeypatch, final_, findings=(), calls=()):
    async def run(question, **kw):
        return {**initial_supervisor_state(question, Budget()), "final": final_, "findings": list(findings)}

    @contextmanager
    def watch(show):
        yield [list(c) for c in calls]
    monkeypatch.setattr(rc.supervisor, "run", run)
    monkeypatch.setattr(rc, "watch", watch)


@pytest.mark.parametrize("final_, findings, calls, why", [
    (final("rate_limit"), [], [], "rate limit"),
    (final(), [finding(), finding("rate_limit")], [], "rate limit in research"),  # the final answer does not say it
    (final(), [finding(result=None, error="APIConnectionError: x")], [], "research crashed"),
    (final(), [], [[Attempt(tool="query_sql", args={}, error="tool server not reachable (ConnectError)")]], "not reachable"),
    (final(), [], [[Attempt(tool="search_documents", args={}, error="no answer after 60 s")]], "no answer"),
    (final(), [], [[Attempt(tool="web_search", args={}, error=f"{UNAVAILABLE} TAVILY_API_KEY is not set")]], "TAVILY"),
    (final(), [], [[Attempt(tool="web_search", args={}, error="Tavily rate limit reached, try again later")]], "Tavily"),
])
def test_a_technical_failure_is_not_saved(monkeypatch, final_, findings, calls, why):
    supervisor_returns(monkeypatch, final_, findings, calls)
    assert why in rc.attempt(D01["supervisor"], {})
    assert not D01["supervisor"].path.exists() and rc.read_log()[0]["saved"] is False


@pytest.mark.parametrize("final_, findings, calls", [
    (final("budget"), [], []),
    (final("no_evidence", answer=generate.REFUSAL), [finding("no_evidence")], []),
    (final("request_too_large"), [finding("request_too_large")], []),  # it would happen again: a limit of the system
    (final(), [], [[Attempt(tool="query_sql", args={"sql": "x"}, error="no such column: nope")]]),
    (final(), [], [[Attempt(tool="save_report", args={}, ran=False, error="unknown tool")]]),
])
def test_the_systems_own_failure_is_a_result(monkeypatch, final_, findings, calls):
    supervisor_returns(monkeypatch, final_, findings, calls)
    assert rc.attempt(D01["supervisor"], {}) == ""
    assert saved(D01["supervisor"])["stop_reason"] == final_.stop_reason


@pytest.mark.parametrize("system", ["classic", "single"])
def test_a_rate_limited_run_is_not_saved(groq_with, system):
    groq_with(fast=DAILY, strong=DAILY)
    assert "ate limit" in rc.attempt(D01[system], {}) and not D01[system].path.exists()


def test_every_retrieved_source_is_saved_cited_ones_first(monkeypatch):
    rows = QueryResult(status="ok", columns=["id"], rows=[["LLM01"]], row_count=1, truncated=False, message="")
    search = Attempt(tool="search_documents", args={}, chunks=[chunk("p1"), chunk("p2")])
    weak = Attempt(tool="search_documents", args={}, chunks=[chunk("p9", score=0.00001)])  # no model read it
    sql = Attempt(tool="query_sql", args={"sql": "SELECT 1"}, table=rows)
    first, second = (Attempt(tool="web_search", args={}, results=[page("https://a", text)]) for text in ("One.", "Two."))
    calls = [[search, weak], [sql], [first], [second]]
    by_ref = {s.ref: (s, text) for c in calls for s, text in rc.evidence(c)}
    cited = [by_ref["SELECT 1"], by_ref["p2"]]
    answer = final(sources=[s.model_copy(update={"n": n}) for n, (s, _) in enumerate(cited, 1)])
    supervisor_returns(monkeypatch, answer, [finding(sources=cited)], calls)
    assert rc.attempt(D01["supervisor"], {}) == ""
    r = saved(D01["supervisor"])
    assert [(s["n"], s["ref"]) for s in r["sources"]] == [(1, "SELECT 1"), (2, "p2"), (3, "p1"), (4, "https://a")]
    assert r["cited"] == [1, 2] and "LLM01" in r["sources"][0]["text"]
    assert "One." in r["sources"][3]["text"] and "Two." in r["sources"][3]["text"]  # same page, two texts


# --- Order, resume, quota ---

def entry(run, saved=False, why="x", tokens=0, at=None):
    return {"at": (at or rc.now()).isoformat(), "run": run.key, "saved": saved, "why": why, "requests": {},
            "tokens": {FAST: tokens}, "http_errors": {}, "quota_left": {FAST: 7}}


def save(*runs, date="2026-12-24T10:00:00+01:00"):
    for r in runs:
        rc.write_json(r.path, {"date": date})


def test_order_and_resume():
    assert (len(rc.ALL_RUNS), rc.ALL_RUNS[0], rc.ALL_RUNS[44].config) == (59, D01["classic"], "full")
    assert rc.next_run(None, []) == D01["classic"]
    save(D01["classic"])
    assert rc.next_run(None, []) == D01["supervisor"]
    save(*D01.values())
    assert rc.next_run(["d01"], []) is None  # its documents-only runs wait for the other full runs
    save(*[r for r in rc.ALL_RUNS if r.config == "full"])
    assert rc.next_run(["d01"], []) == rc.Run("docs_only", "d01", "supervisor")


def test_three_failed_attempts_block_a_run():
    log = [entry(D01["classic"])] * 2 + [entry(D01["classic"], why="interrupted")]
    assert rc.next_run(None, log) == D01["classic"]
    assert rc.next_run(None, [*log, entry(D01["classic"])]) == D01["supervisor"]


@pytest.mark.parametrize("system, fast, strong", [("classic", 0, 2), ("supervisor", 22, 7), ("single", 13, 4)])
def test_quota_needed_to_start(system, fast, strong):
    assert rc.shortage(D01[system], {FAST: fast, STRONG: strong}, []) == ""
    assert "requests left" in rc.shortage(D01[system], {FAST: fast, STRONG: strong - 1}, [])
    if fast:
        assert "requests left" in rc.shortage(D01[system], {FAST: fast - 1, STRONG: strong}, [])


def test_a_web_question_starts_only_if_all_its_missing_runs_fit():
    classic = rc.Run("full", "w01", "classic")
    assert rc.shortage(classic, {FAST: 35, STRONG: 13}, []) == ""
    assert rc.shortage(classic, {FAST: 34, STRONG: 13}, []) and rc.shortage(classic, {FAST: 35, STRONG: 12}, [])
    save(classic, rc.Run("full", "w01", "supervisor"))
    assert rc.shortage(rc.Run("full", "w01", "single"), {FAST: 13, STRONG: 4}, []) == ""


def test_tokens_of_the_last_24_hours():
    old = entry(D01["single"], tokens=150_000, at=rc.now() - timedelta(hours=25))
    assert rc.shortage(D01["supervisor"], PLENTY, [old, entry(D01["single"], tokens=155_000)]) == ""
    assert "tokens" in rc.shortage(D01["supervisor"], PLENTY, [entry(D01["single"], tokens=155_001)])
    assert rc.shortage(D01["classic"], PLENTY, [entry(D01["single"], tokens=199_999)]) == ""  # it does not use that model


def test_status_makes_no_network_call(monkeypatch, capsys):
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network"))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("network"))
    save(rc.Run("full", "w01", "classic"))
    save(rc.Run("full", "w01", "single"), date="2026-12-25T10:00:00+01:00")
    rc.RUNS.joinpath("log.jsonl").write_text("\n".join(json.dumps(entry(D01["classic"], tokens=5)) for _ in range(3)))
    monkeypatch.setattr("sys.argv", ["run_comparison", "--status"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **k: None, raising=False)
    rc.main()
    out = capsys.readouterr().out
    assert "full: 2/45 saved" in out and "BLOCKED after 3 attempts: full/d01-classic (x)" in out
    assert "w01 is a web question answered on different days: 2026-12-24, 2026-12-25" in out
    assert "requests left: openai/gpt-oss-20b: 7" in out and "15/200,000" in out


def test_the_command_runs_in_order_with_the_cache_off_and_stops_at_a_failure(monkeypatch, capsys):
    done = []

    def attempt(run, left):
        assert config.USE_CACHE is False
        done.append(run.system)
        if run.system == "single":
            return "rate limit"
        rc.write_json(run.path, {"execution_s": 1, "rate_limit_wait_s": 0})
        return ""

    async def ok():
        pass
    monkeypatch.setattr(config, "USE_CACHE", True)
    for name, fake in (("attempt", attempt), ("check_server", ok), ("search", lambda q: None),
                       ("read_quota", lambda: dict(PLENTY))):
        monkeypatch.setattr(rc, name, fake)
    monkeypatch.setattr("sys.argv", ["run_comparison", "--questions", "d01", "s01"])
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **k: None, raising=False)
    rc.main()
    assert done == ["classic", "supervisor", "single"] and "NOT SAVED, rate limit" in capsys.readouterr().out


def test_the_quota_check_reads_the_headers_and_a_429_means_none_left(groq_with):
    groq_with(fast=DAILY)
    assert rc.read_quota() == {FAST: 0, STRONG: 42}
    assert rc.read_log()[0]["run"] == "quota check"


def test_saved_runs_do_not_make_the_next_ones_dirty(monkeypatch, tmp_path):
    monkeypatch.undo()  # the real git_state, on a repository of its own
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    (tmp_path / "code.py").write_text("1")
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], cwd=tmp_path, check=True)
    results = tmp_path / "evals" / "results" / "runs"
    results.mkdir(parents=True)
    (results / "a.json").write_text("{}")
    assert rc.git_state()["git_dirty"] is False and len(rc.git_state()["git_commit"]) == 40
    (tmp_path / "evals" / "new.py").write_text("1")
    assert rc.git_state()["git_dirty"] is True
