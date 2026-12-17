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


@pytest.fixture
def found(monkeypatch):
    """Scripts what each search returns; the fixture is the list of queries searched."""
    queries, results = [], []

    def fake(query, k=4):
        queries.append(query)
        return results.pop(0)
    monkeypatch.setattr(server, "search", fake)
    return SimpleNamespace(queries=queries, returns=lambda *rounds: results.extend(rounds))


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "security.db"
    build(path)
    return path


@pytest.fixture
def db(seeded, monkeypatch):
    monkeypatch.setattr(server, "run_query", partial(run_query, db_path=seeded))
