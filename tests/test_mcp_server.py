"""The MCP tools through FastMCP's in-memory client: no network and no models (search is faked), a temporary database
and a temporary reports folder. The slow test at the end starts the real server and talks to it over HTTP."""
import asyncio
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime
from functools import partial

import pytest
from fastmcp import Client

from src.data.query import run_query
from src.data.seed import SCHEMA, build
from src.mcp_server import server
from src.rag import Chunk, config

FAKE_CHUNKS = [
    Chunk(id="p1", text="Treat retrieved content as data.", source="a.pdf", title="Doc A", section="LLM01",
          page_start=3, page_end=4, score=0.91),
    Chunk(id="p2", text="Ask a human before acting.", source="b.pdf", title="Doc B", section="", page_start=7,
          page_end=7, score=0.002),
]


def call(tool: str, args: dict):
    async def go():
        async with Client(server.mcp) as client:
            return await client.call_tool(tool, args, raise_on_error=False)
    return asyncio.run(go())


def list_tools():
    async def go():
        async with Client(server.mcp) as client:
            return {t.name: t for t in await client.list_tools()}
    return asyncio.run(go())


def error_text(result) -> str:
    assert result.is_error
    return result.content[0].text


@pytest.fixture
def fake_search(monkeypatch):
    calls = []

    def fake(query, k=4):
        calls.append((query, k))
        return FAKE_CHUNKS[:k]
    monkeypatch.setattr(server, "search", fake)
    return calls


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "security.db"
    build(path)
    return path


@pytest.fixture
def sql_db(db, monkeypatch):
    monkeypatch.setattr(server, "run_query", partial(run_query, db_path=db))
    return db


@pytest.fixture
def reports(tmp_path, monkeypatch):
    folder = tmp_path / "reports"
    monkeypatch.setattr(server, "REPORTS_DIR", folder)
    return folder


# --- the tool list: what an LLM client sees ---

def test_tools_and_annotations():
    tools = list_tools()
    assert set(tools) == {"search_documents", "query_sql", "web_search", "save_report"}
    assert tools["search_documents"].annotations.readOnlyHint
    assert tools["web_search"].annotations.readOnlyHint and tools["web_search"].annotations.openWorldHint
    assert tools["query_sql"].annotations.readOnlyHint
    save = tools["save_report"].annotations
    assert save.readOnlyHint is False and save.destructiveHint is False
    assert tools["search_documents"].inputSchema["properties"]["k"]["maximum"] == config.TOP_K_CHILDREN
    assert tools["query_sql"].inputSchema["properties"]["max_rows"]["maximum"] == 200
    cell = tools["query_sql"].outputSchema["properties"]["rows"]["items"]["items"]
    assert {t["type"] for t in cell["anyOf"]} == {"string", "integer", "number", "null"}  # not {}: portable schema


def test_sql_description_holds_the_schema_and_working_examples(db):
    description = list_tools()["query_sql"].description
    assert SCHEMA.read_text(encoding="utf-8") in description  # tables, column comments and CHECK value lists
    for question, sql in server.EXAMPLE_QUERIES:
        assert sql in description
        result = run_query(sql, db_path=db)
        assert result.status == "ok" and result.row_count > 0, question


# --- search_documents ---

def test_search_returns_chunks(fake_search):
    result = call("search_documents", {"query": "indirect prompt injection", "k": 2})
    assert not result.is_error
    assert [Chunk.model_validate(c) for c in result.structured_content["result"]] == FAKE_CHUNKS
    assert fake_search == [("indirect prompt injection", 2)]


@pytest.mark.parametrize("args", [{"query": "x", "k": 0}, {"query": "x", "k": 9}, {"query": ""},
                                  {"query": "x" * 1001}])
def test_search_rejects_bad_arguments(fake_search, args):
    assert call("search_documents", args).is_error
    assert fake_search == []  # refused before the tool ran


def test_unexpected_errors_are_masked(monkeypatch):
    def broken(query, k=4):
        raise RuntimeError(r"C:\internal\path\parents.json not found")
    monkeypatch.setattr(server, "search", broken)
    assert error_text(call("search_documents", {"query": "x"})) == "Error calling tool 'search_documents'"


# --- query_sql ---

def test_sql_returns_rows(sql_db):
    result = call("query_sql", {"sql": "SELECT id FROM owasp_llm_risks ORDER BY id", "max_rows": 3})
    assert result.structured_content == {"status": "ok", "columns": ["id"], "rows": [["LLM01"], ["LLM02"], ["LLM03"]],
                                         "row_count": 3, "truncated": True, "message": ""}


def test_sql_write_is_refused(sql_db):
    before = run_query("SELECT count(*) FROM incidents", db_path=sql_db).rows
    assert "not allowed" in error_text(call("query_sql", {"sql": "DELETE FROM incidents"}))
    assert run_query("SELECT count(*) FROM incidents", db_path=sql_db).rows == before


def test_sql_error_reaches_the_llm(sql_db):
    # SQLite's own message, so the LLM can fix its query
    assert error_text(call("query_sql", {"sql": "SELECT nope FROM incidents"})) == "no such column: nope"


@pytest.mark.parametrize("args", [{"sql": "SELECT 1", "max_rows": 201}, {"sql": "SELECT 1", "max_rows": 0},
                                  {"sql": ""}, {"sql": "SELECT 1" + " " * 5000}])
def test_sql_rejects_bad_arguments(sql_db, args):
    assert call("query_sql", args).is_error


# --- save_report ---

def test_report_is_saved_as_sent(reports):
    content = "# Review\n\nLLM01: résumé of the risk.\r\nLine two.\n"
    result = call("save_report", {"title": "Security Review: LLM01!", "content": content})
    name = result.structured_content["result"]
    assert re.fullmatch(r"\d{8}-\d{6}-security-review-llm01\.md", name)
    assert (reports / name).read_bytes() == content.encode("utf-8")  # exact bytes: no newline translation


@pytest.mark.parametrize("title", ["../../etc/passwd", "..\\..\\x", "/abs/path", "C:\\Windows\\x", "...", "!!!"])
def test_title_cannot_leave_the_reports_folder(reports, title):
    name = call("save_report", {"title": title, "content": "x"}).structured_content["result"]
    assert [p.name for p in reports.parent.rglob("*") if p.is_file()] == [name]  # one file, directly in reports/
    assert (reports / name).is_file()


def test_existing_report_is_never_overwritten(reports, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 13, 10, 45, 0)
    monkeypatch.setattr(server, "datetime", FixedClock)
    first = call("save_report", {"title": "Same", "content": "first"}).structured_content["result"]
    second = call("save_report", {"title": "Same", "content": "second"})
    assert error_text(second) == f"{first} already exists: retry in a second"
    assert (reports / first).read_text(encoding="utf-8") == "first"


@pytest.mark.parametrize("args", [{"title": "t", "content": ""}, {"title": "", "content": "x"},
                                  {"title": "t", "content": "x" * (server.MAX_REPORT_CHARS + 1)}])
def test_bad_report_is_refused_and_nothing_written(reports, args):
    assert call("save_report", args).is_error
    assert not reports.exists()


# --- server start ---

def test_failed_warm_up_stops_the_server(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "unset")
    monkeypatch.delenv("HF_HUB_OFFLINE")  # restored to its original state after the test

    def broken(query, k=4):
        raise FileNotFoundError("parents.json")
    monkeypatch.setattr(server, "search", broken)
    monkeypatch.setattr(server.mcp, "run", lambda **_: pytest.fail("server started after a failed warm-up"))
    with pytest.raises(SystemExit, match="src.rag.ingest"):
        server.main()
    assert os.environ["HF_HUB_OFFLINE"] == "1"


# --- the real server over Streamable HTTP ---

@pytest.mark.slow
@pytest.mark.skipif(not (config.INDEX_DIR / "manifest.json").exists(), reason="no RAG index: run src.rag.ingest")
def test_real_server_over_http(tmp_path):
    from src.data.seed import DB_PATH
    from src.mcp_server.check import QUESTION, check
    from src.rag import search
    if not DB_PATH.exists():
        pytest.skip("no database: run python -m src.data.seed")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "server.log"
    env = {**os.environ, "MCP_PORT": str(port), "LANGFUSE_TRACING_ENABLED": "false"}
    with log.open("w") as out:
        proc = subprocess.Popen([sys.executable, "-m", "src.mcp_server.server"], env=env, stdout=out, stderr=out)
    try:
        deadline = time.monotonic() + 600  # the warm-up loads both models: minutes on a slow CPU
        while True:
            if proc.poll() is not None:
                pytest.fail(f"server exited:\n{log.read_text()}")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if time.monotonic() > deadline:
                    pytest.fail(f"server did not start:\n{log.read_text()}")
                time.sleep(1)
        got = asyncio.run(check(f"http://127.0.0.1:{port}/mcp"))
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    assert {t.name for t in got["tools"]} == {"search_documents", "query_sql", "web_search", "save_report"}
    assert [p["id"] for p in got["passages"]] == [c.id for c in search(QUESTION)]  # the tool is search(), unchanged
    assert got["risks"]["row_count"] == 10
    assert "not allowed" in got["refused"].content[0].text
