"""Step 11b: runs the common questions (evals/scenarios.json) on the 3 systems and saves every run, over several days.

Systems: classic (src.rag.pipeline.ask), supervisor (the multi-agent graph), single (the research agent with 3 tools).
45 full runs, then 14 documents-only runs (supervisor and single limited to search_documents). One file per run in
evals/results/runs/<full|docs_only>/: a saved run is never run again. The command stops when the Groq quota cannot
cover the next run, or at the first run that failed for a technical reason (not saved, run again later).

Start the MCP server first:   uv run python -m src.mcp_server.server
Then, once a day:             uv run python -m evals.run_comparison
Only some questions:          uv run python -m evals.run_comparison --questions d01 s01
Progress, no API call:        uv run python -m evals.run_comparison --status
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import groq
import httpx

from src.agents import research, supervisor
from src.agents.state import Attempt, FinalAnswer, Source
from src.core.config import ROOT, settings
from src.core.mcp_client import open_tools
from src.core.tracing import langfuse
from src.rag import config, generate, pipeline, search
from src.ui.steps import watch
from src.web.search import UNAVAILABLE

RUNS = ROOT / "evals" / "results" / "runs"
QUESTIONS = json.loads((ROOT / "evals" / "scenarios.json").read_text(encoding="utf-8"))
FAST, STRONG = settings.fast_model, settings.llm_model
SERVER = None  # the MCP server's URL from settings; the tests put the in-memory server here
CHECKPOINTS = supervisor.CHECKPOINTS
PAUSE_S = 60  # before each run: no system pays for the tokens a minute the previous one used
MAX_ATTEMPTS = 3  # unsaved attempts before a run is skipped: it must not eat the quota every day

# Requests left to start a run: the highest seen or possible by design, plus a margin (docs/decisions.md)
NEEDED = {"classic": {FAST: 0, STRONG: 2}, "supervisor": {FAST: 22, STRONG: 7}, "single": {FAST: 13, STRONG: 4}}
# Groq's 200K tokens a day per model is in no header: the runner adds up its own last 24 h. The fast model only, it is
# the one that gets near the limit.
TOKENS_A_DAY = 200_000
TOKENS_NEEDED = {"classic": 0, "supervisor": 45_000, "single": 25_000}


class Run(NamedTuple):
    config: str  # full | docs_only
    id: str
    system: str

    @property
    def key(self) -> str:
        return f"{self.config}/{self.id}-{self.system}"

    @property
    def path(self) -> Path:
        return RUNS / f"{self.key}.json"

    @property
    def question(self) -> dict:
        return next(q for q in QUESTIONS if q["id"] == self.id)


ALL_RUNS = ([Run("full", q["id"], s) for q in QUESTIONS for s in ("classic", "supervisor", "single")]
            + [Run("docs_only", q["id"], s) for q in QUESTIONS if q["docs_only"] for s in ("supervisor", "single")])


class NotSaved(Exception):
    """The run says nothing about the system (rate limit, lost server...): it is run again later."""


# --- Measuring: the same method for the 3 systems ---

class Recorder:
    """Every HTTP answer of Groq, whichever client asked (classic RAG is sync, the agents async)."""

    def __init__(self):
        self.usage = {m: {"calls": 0, "input_tokens": 0, "output_tokens": 0} for m in (FAST, STRONG)}
        self.errors, self.requests, self.left = Counter(), Counter(), {}
        self.wait_s, self._since = 0.0, None

    def before(self) -> None:
        if self._since is not None:  # the agents' own definition of a wait: from a 429 to the next request
            self.wait_s += time.perf_counter() - self._since
            self._since = None

    def after(self, request: httpx.Request, response: httpx.Response) -> None:
        model, status = json.loads(request.content)["model"], response.status_code
        if left := response.headers.get("x-ratelimit-remaining-requests"):
            self.left[model] = int(left)
        if status == 429:
            self._since = time.perf_counter()
        else:
            self.requests[model] += 1  # what lowers the daily quota: 400s included, 429s not (step 11a)
        if status != 200:
            self.errors[str(status)] += 1
            return
        used, tokens = self.usage[model], response.json()["usage"]
        used["calls"] += 1
        used["input_tokens"] += tokens["prompt_tokens"]
        used["output_tokens"] += tokens["completion_tokens"]

    def tokens(self) -> dict[str, int]:
        return {m: u["input_tokens"] + u["output_tokens"] for m, u in self.usage.items()}


@contextmanager
def recording() -> Iterator[Recorder]:
    recorder = Recorder()
    send, asend = httpx.Client.send, httpx.AsyncClient.send

    def sync(self, request, **kw):
        if request.url.host != "api.groq.com":
            return send(self, request, **kw)
        recorder.before()
        response = send(self, request, **kw)
        recorder.after(request, response)
        return response

    async def async_(self, request, **kw):
        if request.url.host != "api.groq.com":
            return await asend(self, request, **kw)
        recorder.before()
        response = await asend(self, request, **kw)
        recorder.after(request, response)
        return response

    with mock.patch.object(httpx.Client, "send", sync), mock.patch.object(httpx.AsyncClient, "send", async_):
        yield recorder


# --- The 3 systems, each in the same result format ---

def saved_source(s: Source, text: str) -> dict:
    return {"n": s.n, "kind": s.kind, "label": s.label, "ref": s.ref, "text": text}


def evidence(attempts: list[Attempt]) -> list[tuple[Source, str]]:
    """What a worker's models could read of its tool results, as they read it."""
    chunks, tables, pages = research.collect_evidence(attempts)
    return research.numbered_sources({"chunks": chunks, "sql_results": tables, "web_results": pages})


def supervisor_sources(state: dict, calls: list[list[Attempt]]) -> list[dict]:
    """All the retrieved sources: the cited ones keep the answer's [n], the others are numbered after them. The same
    web page can give another text to another worker run: its texts are joined."""
    pool: dict[tuple, tuple[Source, list[str]]] = {}
    for s, text in [x for f in state["findings"] for x in f.sources] + [x for c in calls for x in evidence(c)]:
        texts = pool.setdefault((s.kind, s.ref), (s, []))[1]
        if text not in texts:
            texts.append(text)
    cited = final_answer(state).sources
    out = [saved_source(s, "\n...\n".join(pool.pop((s.kind, s.ref))[1])) for s in cited]
    start = max((s.n for s in cited), default=0) + 1
    return out + [saved_source(s.model_copy(update={"n": n}), "\n...\n".join(texts))
                  for n, (s, texts) in enumerate(pool.values(), start)]


def final_answer(state: dict) -> FinalAnswer:
    """A run the model took for a report request waits for a human: the report is its answer."""
    return state.get("final") or supervisor.conclude(state)


def technical_errors(attempts: list[Attempt]) -> list[str]:
    """Tool errors that are not the system's own mistake. A wrong SQL query, or an unknown tool, is one: valid result."""
    return [f"{a.tool}: {a.error}" for a in attempts if a.ran and (
        a.error.startswith(("tool server not reachable", "no answer after", "Error calling tool", UNAVAILABLE))
        or (a.tool == "web_search" and "Tavily" in a.error))]


def agent_result(final: FinalAnswer, attempts: list[Attempt], sources: list[dict], trace_id: str | None) -> dict:
    if errors := technical_errors(attempts):
        raise NotSaved(errors[0])
    return {"answer": final.answer, "cited": [s.n for s in final.sources], "sources": sources,
            "agents_used": final.agents_used, "tools_used": final.tools_used,
            "tool_calls": [{"tool": a.tool, "args": a.args, "outcome": research.outcome(a)} for a in attempts],
            "confidence": final.confidence, "stop_reason": final.stop_reason, "stop_detail": final.stop_detail,
            "fallback_calls": final.budget_used.fallback_calls, "budget_used": final.budget_used.model_dump(),
            "trace_id": trace_id}


def run_classic(question: str, docs_only: bool) -> dict:
    parents = []

    def kept(*args, **kw):
        found = retrieve(*args, **kw)
        parents.extend(found[0])
        return found
    retrieve = pipeline.retrieve
    with mock.patch.object(pipeline, "retrieve", kept):
        r = pipeline.ask(question)
    sent = parents if r["context_ids"] else []  # below the refusal gate, no model read them
    return {"answer": r["answer"], "cited": [s["n"] for s in r["sources"]],
            "sources": [{"n": n, "kind": "document", "label": generate.source_label(p), "ref": p["id"], "text": p["text"]}
                        for n, p in enumerate(sent, 1)],
            "agents_used": [], "tools_used": [], "tool_calls": [], "confidence": None,
            "stop_reason": r["refused"], "stop_detail": "", "fallback_calls": 0, "budget_used": {},
            "trace_id": r["trace_id"]}


def run_single(question: str, docs_only: bool) -> dict:
    tools = {"search_documents": research.TOOLS["search_documents"]} if docs_only else research.TOOLS
    with mock.patch.object(research, "TOOLS", tools):
        state = asyncio.run(research.run(question, server=SERVER))
    final = state["final"]
    if final.stop_reason == "rate_limit":
        raise NotSaved(f"rate limit: {final.stop_detail}")
    return agent_result(final, state["attempts"], [saved_source(*x) for x in research.numbered_sources(state)],
                        state["trace_id"])


def run_supervisor(question: str, docs_only: bool) -> dict:
    with watch(lambda _: None) as calls:
        state = asyncio.run(supervisor.run(question, server=SERVER, checkpoints=CHECKPOINTS, docs_only=docs_only))
    final = final_answer(state)
    if final.stop_reason == "rate_limit":
        raise NotSaved(f"rate limit: {final.stop_detail}")
    for f in state["findings"]:
        if f.result is None:
            raise NotSaved(f"{f.worker} crashed: {f.error}")
        if f.result.stop_reason == "rate_limit":  # the final answer does not always say it
            raise NotSaved(f"rate limit in {f.worker}: {f.result.stop_detail}")
    return agent_result(final, [a for c in calls for a in c], supervisor_sources(state, calls), state["trace_id"])


SYSTEMS = {"classic": run_classic, "supervisor": run_supervisor, "single": run_single}


# --- Saving ---

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def git_state() -> dict:
    """The saved runs themselves must not make every later run "dirty"."""
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--", ".", ":(exclude)evals/results"))}


def write_json(path: Path, data: dict) -> None:
    """Atomic: an interrupted write never leaves half a file, which would count as saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def now() -> datetime:
    return datetime.now().astimezone()


def read_log() -> list[dict]:
    path = RUNS / "log.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def log(run: str, recorder: Recorder, saved: bool, why: str = "") -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    line = {"at": now().isoformat(timespec="seconds"), "run": run, "saved": saved, "why": why,
            "requests": dict(recorder.requests), "tokens": recorder.tokens(), "http_errors": dict(recorder.errors),
            "quota_left": recorder.left}
    with (RUNS / "log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def attempt(run: Run, left: dict[str, int]) -> str:
    """One run, measured, saved and logged. "" = saved, else why not. left: the daily quota, updated for free."""
    question, info = run.question["question"], git_state()
    with recording() as rec:
        start = time.perf_counter()
        try:
            result, why = SYSTEMS[run.system](question, run.config == "docs_only"), ""
        except KeyboardInterrupt:
            log(run.key, rec, False, "interrupted")
            raise
        except NotSaved as e:
            why = str(e)
        except Exception as e:  # noqa: BLE001 - Groq, MCP or network, many types: logged, and the command stops
            why = f"{type(e).__name__}: {str(e)[:300]}"
        wall = time.perf_counter() - start
    left.update(rec.left)
    if not why:
        write_json(run.path, {
            "id": run.id, "system": run.system, "config": run.config, "question": question, **result,
            "usage": rec.usage, "http_errors": {"429": 0, "400": 0, **rec.errors},
            "execution_s": round(wall - rec.wait_s, 2), "rate_limit_wait_s": round(rec.wait_s, 2),
            "settings": {"llm_model": STRONG, "fast_model": FAST, "temperature": config.LLM_TEMPERATURE,
                         "reasoning_effort": config.LLM_REASONING_EFFORT},
            **info, "date": now().isoformat(timespec="seconds")})
    log(run.key, rec, not why, why)
    return why


# --- What to run next, and whether the quota covers it ---

def is_blocked(run: Run, entries: list[dict]) -> bool:
    return sum(e["run"] == run.key and not e["saved"] and e["why"] != "interrupted" for e in entries) >= MAX_ATTEMPTS


def missing(entries: list[dict]) -> list[Run]:
    return [r for r in ALL_RUNS if not r.path.exists() and not is_blocked(r, entries)]


def next_run(ids: list[str] | None, entries: list[dict]) -> Run | None:
    """The documents-only runs start once no full run is left, whatever --questions says."""
    todo = missing(entries)
    full_left = any(r.config == "full" for r in todo)
    return next((r for r in todo if (not ids or r.id in ids) and (r.config == "full" or not full_left)), None)


def shortage(run: Run, left: dict[str, int], entries: list[dict]) -> str:
    """Why the quota cannot cover this run; "" = it can. A web question's missing runs must all fit, so the 3 systems
    answer it on the same day."""
    group = [run]
    if "web_search" in run.question["expected_tools"]:
        group = [r for r in missing(entries) if (r.config, r.id) == (run.config, run.id)]
    names = " + ".join(r.system for r in group)
    for model in (FAST, STRONG):
        need = sum(NEEDED[r.system][model] for r in group)
        if left[model] < need:
            return f"{model}: {left[model]} requests left, {need} needed for {run.id} ({names})"
    used, need = tokens_last_day(entries), sum(TOKENS_NEEDED[r.system] for r in group)
    if need and used + need > TOKENS_A_DAY:
        return f"{FAST}: {used:,} tokens used in 24 h, {need:,} more needed for {run.id} ({names}), limit {TOKENS_A_DAY:,}"
    return ""


def tokens_last_day(entries: list[dict]) -> int:
    since = now() - timedelta(hours=24)
    return sum(e["tokens"].get(FAST, 0) for e in entries if datetime.fromisoformat(e["at"]) > since)


def read_quota() -> dict[str, int]:
    """One minimal request per model; after that every answer's headers give the number."""
    with recording() as rec:
        for model in (FAST, STRONG):
            try:
                generate._client().with_options(max_retries=0).chat.completions.create(
                    model=model, messages=[{"role": "user", "content": "Say ok."}], reasoning_effort="low",
                    max_completion_tokens=20)
            except groq.RateLimitError:
                rec.left.setdefault(model, 0)
    log("quota check", rec, True)
    return {m: rec.left[m] for m in (FAST, STRONG)}


def status() -> str:
    """Only the saved files and the log: no API call."""
    entries, lines = read_log(), []
    for name in ("full", "docs_only"):
        runs = [r for r in ALL_RUNS if r.config == name]
        lines.append(f"{name}: {sum(r.path.exists() for r in runs)}/{len(runs)} saved")
    todo = missing(entries)
    lines.append("missing: " + (", ".join(r.key for r in todo) or "none"))
    for r in ALL_RUNS:
        if not r.path.exists() and is_blocked(r, entries):
            why = [e["why"] for e in entries if e["run"] == r.key][-1]
            lines.append(f"BLOCKED after {MAX_ATTEMPTS} attempts: {r.key} ({why})")
    for q in QUESTIONS:
        if "web_search" in q["expected_tools"]:
            days = {json.loads(r.path.read_text(encoding="utf-8"))["date"][:10] for r in ALL_RUNS
                    if r.id == q["id"] and r.path.exists()}
            if len(days) > 1:
                lines.append(f"WARNING: {q['id']} is a web question answered on different days: {', '.join(sorted(days))}")
    if entries:
        seen = {m: f"{e['quota_left'][m]} (at {e['at'][:16]})" for e in entries for m in e["quota_left"]}
        lines += [f"last quota seen, requests left: {m}: {x}" for m, x in seen.items()]
    lines.append(f"tokens used in 24 h on {FAST}: {tokens_last_day(entries):,}/{TOKENS_A_DAY:,}")
    return "\n".join(lines)


async def check_server() -> None:
    async with open_tools(research.TOOLS, SERVER):
        pass


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", nargs="+", metavar="ID", choices=[q["id"] for q in QUESTIONS])
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(status())
        return
    if not next_run(args.questions, read_log()):
        print("Nothing to run.\n" + status())
        return
    config.USE_CACHE = False
    try:
        asyncio.run(check_server())
    except Exception as e:  # noqa: BLE001 - FastMCP raises several types when it cannot connect
        sys.exit(f"MCP server: {e}\nStart it first: uv run python -m src.mcp_server.server")
    search("warm up")  # loads the models: classic RAG searches in this process
    left = read_quota()
    print("requests left: " + ", ".join(f"{m} {n}" for m, n in left.items()), flush=True)
    while run := next_run(args.questions, read_log()):
        if why := shortage(run, left, read_log()):
            print(f"Stopped, run the command again later. {why}")
            break
        time.sleep(PAUSE_S)
        if why := attempt(run, left):
            print(f"{run.key}: NOT SAVED, {why}\nStopped, run the command again later.")
            break
        r = json.loads(run.path.read_text(encoding="utf-8"))
        print(f"{run.key}: saved, {r['execution_s']:.0f} s + {r['rate_limit_wait_s']:.0f} s wait, left {left}", flush=True)
    langfuse.flush()


if __name__ == "__main__":
    main()
