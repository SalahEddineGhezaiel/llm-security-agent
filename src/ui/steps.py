"""The page's logic that needs no Streamlit: the live progress, the ordered steps, why a run stopped in plain words,
and the human's decision.

The State holds everything the page shows except each worker's tool calls (it keeps only their names): a worker's own
State is thrown away when it returns. `watch` sees them pass, so the agents don't change for the page.
"""
import asyncio
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.tracers.context import register_configure_hook

from src.agents import supervisor
from src.agents.research import outcome
from src.agents.state import EVIDENCE, Approval, Attempt, SupervisorState

AGENTS = {"supervisor": "Supervisor", "research": "Documents agent", "data": "SQL agent", "web": "Web agent",
          "report": "Report agent"}
# What each node does, shown while it runs. A node that is not here (finish, approve) takes no time.
RUNNING = {"guard": "Checking the message", "rewrite": "Reading the conversation",
           "supervisor": "Supervisor: choosing the next step", "report": "Report agent: writing and checking the report"}
WORKER_RUNNING = {"route": "choosing what to search", "retrieve": "searching", "grade": "checking the results",
                  "reformulate": "rephrasing the search", "generate": "writing an answer",
                  "critic": "checking the answer against its sources"}
# One per StopReason (tested)
REASONS = {
    "budget": "Stopped early: the budget for this question was used up.",
    "rate_limit": "Stopped early: Groq's rate limit was reached. Try again in a few minutes.",
    "request_too_large": "Stopped early: one request was too large for the model's limit.",
    "guardrail": "Refused by the input guardrail: nothing was searched.",
    "no_evidence": "Nothing relevant was found in the sources.",
    "partial_evidence": "Only a part of the question could be answered from the sources.",
    "not_approved": "The answer did not pass the checks against its sources, so it was not used.",
    "claims_dropped": "Some claims were left out because the checks could not verify them.",
    "tool_error": "A search tool failed.",
}


# --- The live progress ---

_watcher: ContextVar[AsyncCallbackHandler | None] = ContextVar("ui_watcher", default=None)
# LangChain adds the handler held by this variable to every run started while it is set: LangGraph's nodes included,
# and the workers' subgraphs, with no change to `supervisor.run`.
register_configure_hook(_watcher, inheritable=True)


class Watcher(AsyncCallbackHandler):
    """Async on purpose: LangChain calls an async handler on the event loop, so in Streamlit's own script thread, the
    only one that may write to the page (a sync handler would run in another thread)."""

    def __init__(self, show: Callable[[str], None]):
        self.show = show
        self.calls: list[list[Attempt]] = []  # one list per worker run, in the order of state["findings"]
        self.searches = set()

    async def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, name=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        if name != node:  # a model or an edge inside the node, not the node itself
            return
        path = metadata["langgraph_checkpoint_ns"].split("|")  # "research:<id>|retrieve:<id>" inside a worker
        if len(path) == 1:
            if node in ("research", "data", "web"):
                self.calls.append([])
            label = RUNNING.get(node)
        else:
            doing = WORKER_RUNNING.get(node)
            label = doing and f"{AGENTS[path[0].split(':')[0]]}: {doing}"
            if node == "retrieve":
                self.searches.add(run_id)
        if label:
            self.show(label)

    async def on_chain_end(self, outputs, *, run_id, **kwargs):
        if run_id in self.searches:
            self.calls[-1] += outputs["attempts"]


@contextmanager
def watch(show: Callable[[str], None]) -> Iterator[list[list[Attempt]]]:
    """Calls show(text) at each step of the run started inside the block. Yields the tool calls, filled in meanwhile."""
    watcher = Watcher(show)
    token = _watcher.set(watcher)
    try:
        yield watcher.calls
    finally:
        _watcher.reset(token)


# --- The human's decision ---

_deciding = threading.Lock()


def resume_once(thread_id: str, approval: Approval) -> dict | str:
    """`supervisor.resume`, one at a time. On a click, Streamlit starts a new script thread without waiting for the
    running one, so a double click (or two tabs) found the run waiting twice and saved the report twice (seen in the
    browser). The second one now waits, then is told that the run is finished.
    shortcut: a CLI --resume at the same moment is another process, not covered; see `supervisor.resume`."""
    with _deciding:
        return asyncio.run(supervisor.resume(thread_id, approval))


# --- Text for st.markdown ---

def safe(text: str) -> str:
    """An answer keeps its Markdown, but shows no image: a malicious page could get one written into the answer, and
    loading it would send data to its server. It becomes a link. $ is escaped: Streamlit reads $...$ as a formula.
    A report's source list keeps one source per line: Markdown would join them."""
    return re.sub(r"\n(?=\[\d)", "  \n", text.replace("![", "[").replace("$", r"\$"))


def plain(text: str) -> str:
    """Text that is not Markdown (a page title, a query, an error) on one line, shown as it is."""
    return "".join(f"\\{c}" if c in r"\`*_{}[]()<>#+-.!|~$:" else c for c in " ".join(str(text).split()))


# --- After the run ---

def notices(state: SupervisorState) -> list[str]:
    """Why the run, or one of its agents, stopped short. [] = nothing to say."""
    final = state["final"]
    found = [REASONS[final.stop_reason]] if final and final.stop_reason else []
    for f in state["findings"]:
        if not f.result:
            found.append(f"{AGENTS[f.worker]}: it failed.")
        elif f.result.stop_reason:
            found.append(f"{AGENTS[f.worker]}: {REASONS[f.result.stop_reason]}")
    return list(dict.fromkeys(found))


def steps(state: SupervisorState, calls: list[list[Attempt]]) -> list[str]:
    """The run in order, one Markdown line per step. Rebuilt from the State; calls comes from `watch`, and is empty for
    a run reopened after a page reload."""
    refused = plain(state["stop_detail"]) if state["stop_reason"] == "guardrail" else ""
    rewritten = state["question"] != state["asked"]
    if refused and not rewritten:
        return [f"**Guardrail**: refused, {refused}"]
    lines = ["**Guardrail**: passed"]
    if not state["history"]:
        lines.append("**Memory**: first question, nothing to rewrite")
    elif rewritten:
        lines.append(f"**Memory**: rewritten as “{plain(state['question'])}”")
    else:
        lines.append("**Memory**: the agents got your own words")
    if refused:
        return [*lines, f"**Guardrail**: refused, {refused}"]

    for i, f in enumerate(state["findings"]):
        by = " (order fixed by code: this is a report)" if state["wants_report"] else ""
        lines.append(f"**Supervisor** → {AGENTS[f.worker]}: “{plain(f.task)}”{by}")
        if i < len(calls):
            lines += [f"**{AGENTS[f.worker]}** `{a.tool}` {plain(a.args.get('sql') or a.args.get('query') or a.args)}"
                      f" → {plain(outcome(a))}" for a in calls[i]]
        elif f.result and f.result.tools_used:
            lines.append(f"**{AGENTS[f.worker]}** used {', '.join(f'`{t}`' for t in f.result.tools_used)}")
        used = f", {f.result.budget_used.llm_calls} LLM calls" if f.result else ""
        lines.append(f"**Check by code**: {f.status}{f' ({plain(f.detail)})' if f.detail else ''}{used}")

    if report := state["report"]:
        verdict = (f"{report.dropped} claim(s) left out" if report.dropped else
                   "some claims could not be verified" if report.feedback else "passed the checks")
        lines.append(f"**Report agent** wrote “{plain(report.title)}”: {verdict}")
        approval = state["approval"]
        lines.append(f"**Human approval**: {approval.decision}" if approval else "**Human approval**: waiting for you")
        if state["saved"]:
            lines.append(f"**Save**: `{state['saved']}`")
    elif state["stop_reason"]:
        lines.append(f"**Supervisor** → stop: {plain(state['stop_detail'])}")
    elif state["findings"]:
        joined = any(f.status in EVIDENCE for f in state["findings"])
        lines.append("**Supervisor** → finish: " + ("the checked answers are joined" if joined else "no checked answer to use"))
    else:
        lines.append("**Supervisor** → finish: no agent needed, not a question about LLM security")
    return lines + [f"**Note**: {plain(x)}" for x in state["fallbacks"]]
