"""Budgets: hard limits on what an agent may spend, with the usage so far. A Budget lives in the graph State.

Tokens and seconds are only known after a call, so they can overshoot by the call that crossed the limit plus the final
answer. Calls are counted exactly and never pass their limit.
"""
from pydantic import BaseModel, ConfigDict, Field


class Budget(BaseModel):
    model_config = ConfigDict(frozen=True)  # nodes return a charged copy as their State update, never edit it in place

    # Why these limits: the research loop needs at most 14 LLM calls (2 search retries: 9, then 3 reviews and 2
    # rewrites) and 3 tool calls, so a normal run is only ever stopped by tokens or time.
    max_llm_calls: int = Field(14, ge=2)  # at least one to route and one to answer
    max_tool_calls: int = 4
    max_tokens: int = 60_000
    max_seconds: float = 180
    max_rate_limit_wait_s: float = 120  # enforced inside the calls (src/core/llm.py), so `short_of` doesn't check it

    llm_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
    seconds: float = 0  # spent in LLM and tool calls, not wall clock: waiting for a human (step 7) must not count
    rate_limit_wait_s: float = 0  # waiting for Groq's rate limits, not part of `seconds`
    fallback_calls: int = 0  # LLM calls (included in llm_calls) that the strong model answered for the fast one

    def charge(self, llm_calls: int = 0, tool_calls: int = 0, tokens: int = 0, seconds: float = 0,
               rate_limit_wait_s: float = 0, fallback_calls: int = 0) -> "Budget":
        return self.model_copy(update={
            "llm_calls": self.llm_calls + llm_calls, "tool_calls": self.tool_calls + tool_calls,
            "tokens": self.tokens + tokens, "seconds": self.seconds + seconds,
            "rate_limit_wait_s": self.rate_limit_wait_s + rate_limit_wait_s,
            "fallback_calls": self.fallback_calls + fallback_calls})

    def short_of(self, llm_calls: int = 0, tool_calls: int = 0) -> str | None:
        """Which limit stops this much more work, as "tokens 41,200/40,000"; None when there is room for it."""
        if self.tokens >= self.max_tokens:
            return f"tokens {self.tokens:,}/{self.max_tokens:,}"
        if self.seconds >= self.max_seconds:
            return f"seconds {self.seconds:.0f}/{self.max_seconds:.0f}"
        if self.llm_calls + llm_calls > self.max_llm_calls:
            return f"LLM calls {self.llm_calls}/{self.max_llm_calls}, {llm_calls} more needed"
        if self.tool_calls + tool_calls > self.max_tool_calls:
            return f"tool calls {self.tool_calls}/{self.max_tool_calls}, {tool_calls} more needed"
        return None
