"""Web search through Tavily: the layer behind the web_search tool (step 8), like src/data/query.py for query_sql.

One plain HTTP call (httpx), with the settings decided in step 8 (docs/decisions.md): basic depth, 5 results, no
Tavily-written answer, no raw page content, the published date when Tavily has one. Each result's text is cut, because
everything the agent reads goes to Groq, which allows gpt-oss-20b 8K tokens a minute.

Errors are WebSearchError with a fixed one-line message: never Tavily's response body, never the key. The three that a
retry cannot fix start with UNAVAILABLE, so the agent stops using the tool instead of searching again (research.py).
No result is an empty list, not an error: the agent can reformulate and search again.
"""
import re

import httpx
from pydantic import BaseModel

from src.core.config import settings

URL = "https://api.tavily.com/search"
MAX_RESULTS = 5
MAX_CONTENT_CHARS = 1000  # per result: 5 results ~ 5,750 characters ~ 1,450 tokens, less than one document search
TIMEOUT_S = 15  # shorter than the agents' MCP tool timeout (research.TOOL_TIMEOUT, 60 s), so this one answers first
UNAVAILABLE = "web search unavailable:"  # the start of every error a retry cannot fix
TRANSPORT: httpx.AsyncBaseTransport | None = None  # tests put a fake Tavily here (httpx.MockTransport)


class WebResult(BaseModel):
    title: str
    url: str
    content: str  # Tavily's extract of the page, cut to MAX_CONTENT_CHARS
    published_date: str | None = None  # Tavily's estimate; None when it has none


class WebSearchError(Exception):
    """One line, safe to show to the agent and the user."""


def cut(text: str, limit: int) -> str:
    """At most `limit` characters, plus " [cut]" when shortened: after the last sentence end if that keeps at least
    half, else after the last whole word."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s)", head)]
    if ends and ends[-1] >= limit // 2:
        head = head[:ends[-1]]
    elif " " in head:
        head = head[:head.rindex(" ")]
    return head.rstrip() + " [cut]"


async def search_web(query: str) -> list[WebResult]:
    key = settings.tavily_api_key  # read at call time: the server starts without a key, and the other tools work
    if key is None:
        raise WebSearchError(f"{UNAVAILABLE} TAVILY_API_KEY is not set")
    body = {"query": query, "search_depth": "basic", "max_results": MAX_RESULTS, "include_answer": False,
            "include_raw_content": False, "include_published_date": True}
    try:
        async with httpx.AsyncClient(transport=TRANSPORT, timeout=TIMEOUT_S) as client:
            response = await client.post(URL, json=body, headers={"Authorization": f"Bearer {key.get_secret_value()}"})
    except httpx.TimeoutException:
        raise WebSearchError(f"Tavily gave no answer after {TIMEOUT_S} s") from None
    except httpx.HTTPError as e:
        raise WebSearchError(f"Tavily not reachable ({type(e).__name__})") from None
    match response.status_code:
        case 200:
            pass
        case 401:
            raise WebSearchError(f"{UNAVAILABLE} invalid Tavily API key")
        case 429:
            raise WebSearchError("Tavily rate limit reached, try again later")
        case 432 | 433:
            raise WebSearchError(f"{UNAVAILABLE} Tavily credits or plan limit used up")
        case code:
            raise WebSearchError(f"Tavily error (HTTP {code})")
    try:
        results = response.json()["results"]
        return [WebResult(title=r.get("title") or r["url"], url=r["url"], content=cut(r.get("content") or "", MAX_CONTENT_CHARS),
                          published_date=r.get("published_date") or None) for r in results]
    except (ValueError, KeyError, TypeError):
        raise WebSearchError("Tavily returned an answer in an unexpected format") from None
