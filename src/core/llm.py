"""The agents' chat models (LangChain's ChatGroq). The old RAG pipeline keeps the groq SDK (src/rag/generate.py)."""
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import groq
import httpx
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from src.core.config import settings


@dataclass
class RateLimitWait:
    """Time spent waiting because Groq answered 429: from each 429 to the request that followed it."""
    limit: float = math.inf
    seconds: float = 0
    since: float | None = None


_wait: ContextVar[RateLimitWait | None] = ContextVar("rate_limit_wait", default=None)


@contextmanager
def measure_rate_limit_wait(limit: float = math.inf) -> Iterator[RateLimitWait]:
    """Measures the waits of the LLM calls made inside the `with`. The groq SDK sleeps and retries internally, so only
    the HTTP hooks below see when a wait starts and ends. A ContextVar keeps concurrent calls apart.
    limit: a wait that would pass it is not started, and the call fails with RateLimitError instead."""
    wait = RateLimitWait(limit)
    token = _wait.set(wait)
    try:
        yield wait
    finally:
        _wait.reset(token)


async def _on_response(response: httpx.Response) -> None:
    if response.status_code == 429 and (wait := _wait.get()):
        wait.since = time.perf_counter()
        if wait.seconds + _next_wait(response.headers) > wait.limit:
            response.headers["x-should-retry"] = "false"  # the SDK reads it before sleeping: it raises at once


def _next_wait(headers: httpx.Headers) -> float:
    """How long the SDK will sleep: what Groq asks for, up to 60 s. Otherwise its own short backoff, at most 1 s here."""
    try:
        asked = float(headers.get("retry-after", ""))
    except ValueError:
        return 1
    return asked if 0 < asked <= 60 else 1


async def _on_request(request: httpx.Request) -> None:
    if (wait := _wait.get()) and wait.since is not None:
        wait.seconds += time.perf_counter() - wait.since
        wait.since = None


def chat_model(name: str, temperature: float = 0) -> ChatGroq:
    """name: settings.fast_model or settings.llm_model. Retries cover rate limits, timeouts and server errors."""
    return ChatGroq(model=name, api_key=settings.groq_api_key, temperature=temperature,
                    reasoning_effort="low",  # gpt-oss: hidden reasoning tokens cost latency and budget
                    timeout=60, max_retries=2,
                    http_async_client=groq.DefaultAsyncHttpxClient(
                        event_hooks={"request": [_on_request], "response": [_on_response]}))


def fast_chat_model() -> Runnable:
    """The fast model, replaced by the strong one for a call that is still rate limited after the retries.

    The groq SDK waits when Groq says to retry within 60 s (the per-minute limits), so those calls stay on the fast
    model. A used-up daily quota asks for minutes: the SDK gives up after about 1.5 s and the fallback answers."""
    fast = chat_model(settings.fast_model)
    if settings.fast_model == settings.llm_model:
        return fast
    return fast.with_fallbacks([chat_model(settings.llm_model)], exceptions_to_handle=(groq.RateLimitError,))
