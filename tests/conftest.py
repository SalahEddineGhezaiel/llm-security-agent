import os

# Runs before any src import: tests never send traces, even with real Langfuse keys in .env. Settings and the Langfuse
# SDK both read this variable. tests/test_tracing.py covers the missing-keys path on its own.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"

# Fixtures shared by the agent tests (test_research_agent.py, test_supervisor.py). Imported after the line above.
from functools import partial
from types import SimpleNamespace

import pytest

from src.data.query import run_query
from src.data.seed import build
from src.mcp_server import server
from src.web.search import WebResult, WebSearchError


@pytest.fixture
def found(monkeypatch):
    """Scripts what each search returns; the fixture is the list of queries searched."""
    queries, results = [], []

    def fake(query, k=4):
        queries.append(query)
        return results.pop(0)
    monkeypatch.setattr(server, "search", fake)
    return SimpleNamespace(queries=queries, returns=lambda *rounds: results.extend(rounds))


@pytest.fixture
def web(monkeypatch):
    """Scripts what each web search returns: a list of WebResult, or an error message (raised as WebSearchError).
    The fixture is the list of queries searched. No key, no network: the MCP tool's own code runs, Tavily does not."""
    queries, results = [], []

    async def fake(query):
        queries.append(query)
        got = results.pop(0)
        if isinstance(got, str):
            raise WebSearchError(got)
        return got
    monkeypatch.setattr(server, "search_web", fake)
    return SimpleNamespace(queries=queries, returns=lambda *rounds: results.extend(rounds))


def page(url="https://news.test/a", content="Attackers hid instructions in a shared document.", title="Attack news",
         date="2026-11-03"):
    return WebResult(title=title, url=url, content=content, published_date=date)


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "security.db"
    build(path)
    return path


@pytest.fixture
def db(seeded, monkeypatch):
    monkeypatch.setattr(server, "run_query", partial(run_query, db_path=seeded))
