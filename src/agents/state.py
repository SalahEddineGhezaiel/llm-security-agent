"""The Research agent's State and the Pydantic models its nodes exchange."""
import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import ToolCall
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.core.budgets import Budget
from src.core.config import MAX_REPORT_CHARS, MAX_REPORT_TITLE
from src.data.query import QueryResult
from src.rag import Chunk
from src.web.search import WebResult

# Why the run stopped before it had an approved answer from sufficient evidence
# claims_dropped: the last draft was approved once the claims the judge rejected were left out (step 7.5b)
# tool_error: no evidence because the tool failed, not because it found nothing (step 8)
# request_too_large: one request was larger than the model's tokens-a-minute limit; Groq answers 413 (step 8)
# guardrail: the input check refused the message, or its rewritten question; no worker ran (step 9)
StopReason = Literal["budget", "no_evidence", "partial_evidence", "not_approved", "claims_dropped", "rate_limit",
                     "tool_error", "request_too_large", "guardrail"]


class Attempt(BaseModel):
    """One tool call and what came back, good or bad."""
    tool: str
    args: dict
    ran: bool = True  # False: skipped, the tool budget was used up
    error: str = ""  # one line; "" when the tool answered
    chunks: list[Chunk] = []  # search_documents
    table: QueryResult | None = None  # query_sql
    results: list[WebResult] = []  # web_search

    @property
    def top_score(self) -> float:
        """Not the first chunk's score: passages come in retrieval order, not sorted by score."""
        return max((c.score for c in self.chunks), default=0.0)


class SqlResult(BaseModel):
    """A query that returned rows: evidence, like a Chunk."""
    sql: str
    table: QueryResult


class Grade(BaseModel):
    """The grader's structured output."""
    model_config = ConfigDict(extra="forbid")  # required by Groq's strict JSON schema mode

    sufficient: bool = Field(description="true only if the evidence answers every part of the question")
    missing: str = Field(description="What the evidence does not answer, in one short sentence. Empty if sufficient.")


class Critique(BaseModel):
    """The critic's verdict on the current draft."""
    approved: bool
    feedback: str = ""  # what to fix, one line per problem; also says why a draft was not checked
    rewrite: bool = False  # True: send it back to the writer


class Source(BaseModel):
    """A source the answer cites."""
    n: int  # the [n] in the answer
    kind: Literal["document", "sql", "web"]
    label: str  # for people: title, pages and section, "Security database", or a web page's title and date
    ref: str  # for code: the chunk id, the SQL query, or the web page's URL
    published: str | None = None  # a web page's publication date, as the search gave it: the critic's date check


class FinalAnswer(BaseModel):
    answer: str
    sources: list[Source]
    agents_used: list[str]
    tools_used: list[str]
    confidence: Literal["high", "medium", "low"]  # set by rule in `finish`, not by the model
    budget_used: Budget
    stop_reason: StopReason | None = None
    stop_detail: str = ""


class ResearchState(TypedDict):
    question: str  # the user's words, never changed
    query: str  # what to look for now: the question at first, then what `reformulate` writes
    route: Literal["direct", "documents", "sql", "web"] | None  # the latest routing decision
    pending: list[ToolCall]  # tool calls chosen by `route`, not run yet
    attempts: Annotated[list[Attempt], operator.add]  # the reducer appends: a node returns only its new attempts
    chunks: list[Chunk]  # evidence: only what passed the gate in `grade`
    sql_results: list[SqlResult]  # evidence: only what passed the gate in `grade`
    web_results: list[WebResult]  # evidence: one per URL (a later different text for it is appended)
    grade: Grade | None
    retries: int
    draft: str | None  # the answer text
    drafts: int  # how many `generate` has written
    critique: Critique | None  # of the current draft; None until the critic has seen it
    budget: Budget
    stop_reason: StopReason | None
    stop_detail: str
    final: FinalAnswer | None
    trace_id: str | None  # the Langfuse trace of this run, set by `run`; None when tracing is off


def initial_state(question: str, budget: Budget | None = None) -> ResearchState:
    return ResearchState(
        question=question, query=question, route=None, pending=[], attempts=[], chunks=[], sql_results=[], web_results=[], grade=None,
        retries=0, draft=None, drafts=0, critique=None, budget=budget or Budget(), stop_reason=None, stop_detail="", final=None,
        trace_id=None)


# --- The supervisor's shared State (supervisor.py) ---

Worker = Literal["research", "data", "web", "report"]

# What the supervisor's `verify` makes of a worker's result. Only the first two are evidence.
FindingStatus = Literal["verified", "partial", "refused", "not_approved", "incomplete", "empty", "failed"]
EVIDENCE = ("verified", "partial")


class Finding(BaseModel):
    """One worker run. The worker fills in what it got; the supervisor sets `status` before anything uses it."""
    worker: Worker
    task: str
    result: FinalAnswer | None = None  # None: the worker raised, see `error`
    sources: list[tuple[Source, str]] = []  # the cited sources with their text, for the report's code checks
    error: str = ""
    status: FindingStatus | None = None
    detail: str = ""  # why it is not evidence, or what a partial answer is missing


class RouteDecision(BaseModel):
    """The supervisor's structured output. Every field is required: Groq's strict JSON mode needs that."""
    model_config = ConfigDict(extra="forbid")

    next: Literal["research", "data", "web", "report", "finish"]
    whole: bool = Field(description="true when this worker alone can answer the user's entire question: it then gets "
                                    "the question in the user's own words, and task is ignored")
    task: str = Field(description="When whole is false: the words of the user's question this worker answers, copied. "
                                  "Empty otherwise.")
    subject: str = Field(description="The topic of this worker's part (or of the report), copied from the user's "
                                     "question, for example LLM05 or data poisoning")
    wants_report: bool = Field(description="true only if the user asks for a report to be written; false for a "
                                           "question, even one about reports or incidents")


class DocsDecision(RouteDecision):
    """Documents-only runs (step 11b): the schema itself offers no other worker."""
    next: Literal["research", "finish"]


class ReportDraft(BaseModel):
    title: str
    content: str  # Markdown
    sources: list[Source]  # the sources it cites, numbered as in content
    feedback: str = ""  # what the code checks still found wrong; "" = passed
    dropped: int = 0  # claims left out of content (listed in feedback): the rest passed the checks


class Approval(BaseModel):
    """The human's decision on the report, sent on resume. A trust boundary: checked here, before the graph uses it.
    approve: the `approve` node fills title and content with the exact text it showed. edit: the human's text, which
    must fit save_report's own limits, so an edit is refused now rather than when saving."""
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "edit", "reject"]
    title: str = Field("", max_length=MAX_REPORT_TITLE)
    content: str = Field("", max_length=MAX_REPORT_CHARS)

    @model_validator(mode="after")
    def edit_has_text(self) -> "Approval":
        if self.decision == "edit" and not (self.title.strip() and self.content.strip()):
            raise ValueError("an edit needs a title and a content")
        return self


class SupervisorState(TypedDict):
    asked: str  # the user's words, never changed
    question: str  # what the agents see: `asked`, or its standalone rewrite when there is history (step 9)
    history: list[dict]  # the conversation's earlier turns, {"question", "answer"}, oldest first; the caller keeps them
    decision: RouteDecision | None  # written by `supervisor`, read by `after_supervisor` and the worker it names
    result: Finding | None  # a worker's raw result, not checked yet: only `supervisor` reads it
    findings: Annotated[list[Finding], operator.add]  # checked results; `supervisor` appends after `verify`
    report: ReportDraft | None  # written by `report`; saving it waits for a human's approval
    proposal: dict | None  # what the human is shown (`supervisor.proposal`), fixed once; approve saves its title and content
    approval: Approval | None  # the human's decision, written by `approve`; its title and content are what `save` saves
    saved: str  # the file name save_report returned; "" = not saved
    error: str  # the last failed save or refused decision, shown at the next approval; "" = none
    worker_runs: int  # the supervisor's own local budget
    wants_report: bool  # set once by the routing model, never reset: code then fixes the order (research, data, report)
    report_subject: str  # a report run's checked subject; "" = it failed its check, the workers get the user's question
    fallbacks: Annotated[list[str], operator.add]  # copied parts code rejected: that worker got the whole question
    budget: Budget  # the global budget: every node charges it
    stop_reason: StopReason | None
    stop_detail: str
    final: FinalAnswer | None
    trace_id: str | None


def initial_supervisor_state(question: str, budget: Budget, trace_id: str | None = None,
                             history: list[dict] | None = None) -> SupervisorState:
    return SupervisorState(asked=question, question=question, history=list(history or []), decision=None, result=None, findings=[], report=None, proposal=None, approval=None, saved="",
                           error="", worker_runs=0, wants_report=False, report_subject="",
                           fallbacks=[],
                           budget=budget, stop_reason=None, stop_detail="", final=None, trace_id=trace_id)
