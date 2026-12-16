"""The Research agent's State and the Pydantic models its nodes exchange."""
import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import ToolCall
from pydantic import BaseModel, ConfigDict, Field

from src.core.budgets import Budget
from src.data.query import QueryResult
from src.rag import Chunk

# Why the run stopped before it had an approved answer from sufficient evidence
StopReason = Literal["budget", "no_evidence", "partial_evidence", "not_approved", "rate_limit"]


class Attempt(BaseModel):
    """One tool call and what came back, good or bad."""
    tool: str
    args: dict
    ran: bool = True  # False: skipped, the tool budget was used up
    error: str = ""  # one line; "" when the tool answered
    chunks: list[Chunk] = []  # search_documents
    table: QueryResult | None = None  # query_sql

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
    kind: Literal["document", "sql"]
    label: str  # for people: title, pages and section, or "Security database"
    ref: str  # for code: the chunk id, or the SQL query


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
    route: Literal["direct", "documents", "sql"] | None  # the latest routing decision
    pending: list[ToolCall]  # tool calls chosen by `route`, not run yet
    attempts: Annotated[list[Attempt], operator.add]  # the reducer appends: a node returns only its new attempts
    chunks: list[Chunk]  # evidence: only what passed the gate in `grade`
    sql_results: list[SqlResult]  # evidence: only what passed the gate in `grade`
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
        question=question, query=question, route=None, pending=[], attempts=[], chunks=[], sql_results=[], grade=None,
        retries=0, draft=None, drafts=0, critique=None, budget=budget or Budget(), stop_reason=None, stop_detail="", final=None,
        trace_id=None)
