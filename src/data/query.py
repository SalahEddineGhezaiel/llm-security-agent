"""Read-only SQL access to src/data/security.db: the layer behind the query_sql tool (step 3).

The SQL is written by an LLM, so it is untrusted input (a prompt injection could steer it). Every limit below is
enforced by SQLite itself, not by inspecting the query text: keyword filters are bypassed with comments, mixed case or
`WITH ... DELETE`, while SQLite knows exactly what each statement does.
- The file is opened with mode=ro: this connection cannot write the database at all.
- An authorizer allows only reads (SELECT, table/column reads, functions, recursive CTEs) and denies everything else:
  writes, schema changes, PRAGMA, ATTACH, transactions. It is also what stops `VACUUM INTO 'copy.db'`, which mode=ro
  allows (it writes a new file, and starts with an ATTACH).
- One statement only: sqlite3's execute() rejects a second one.
- Row limit by fetching at most max_rows + 1 rows (no SQL rewriting); a time limit and a value-size limit stop runaway
  queries.
Errors come back as QueryResult(status="error") with SQLite's one-line message, so the LLM can fix its query; never a
traceback.
"""
import sqlite3
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.data.seed import DB_PATH

MAX_ROWS = 50  # default: covers any filtered list (10 risks, ~330 mappings, ~20 incidents), keeps the LLM context small
ROW_CAP = 200  # ceiling, whatever the caller asks
TIMEOUT_S = 2.0  # every query here takes milliseconds; this only stops endless WITH RECURSIVE or huge cross joins
MAX_VALUE_BYTES = 1_000_000  # largest string/blob a query may build: zeroblob(1e9) would otherwise allocate 1 GB

ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class QueryResult(BaseModel):
    status: Literal["ok", "error"]
    columns: list[str] = []
    # What SQLite returns (blobs become '<n bytes>' text below). A typed cell, not Any: an empty JSON schema
    # is refused by some MCP clients (MCP Inspector's schema-portability warning).
    rows: list[list[str | int | float | None]] = []
    row_count: int = 0  # rows returned
    truncated: bool = False  # more rows matched than were returned: refine the query or raise max_rows
    message: str = ""  # why it failed (status "error")


def _authorize(action: int, *_) -> int:
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """A read-only connection to the database, before the authorizer and limits are added."""
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def run_query(sql: str, max_rows: int = MAX_ROWS, db_path: Path = DB_PATH) -> QueryResult:
    """Run one read-only SELECT (or WITH ... SELECT) and return at most max_rows rows (capped at ROW_CAP)."""
    if not db_path.exists():
        return QueryResult(status="error", message="database not built: run `python -m src.data.seed`")
    max_rows = max(1, min(max_rows, ROW_CAP))
    conn = connect(db_path)
    try:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        conn.set_authorizer(_authorize)
        deadline = time.monotonic() + TIMEOUT_S
        # Called every 10k virtual-machine steps; a true return aborts the query ("interrupted").
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        cursor = conn.execute(sql)
        if cursor.description is None:
            return QueryResult(status="error", message="not a query: send a single SELECT statement")
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(max_rows + 1)
    except sqlite3.Error as e:
        return QueryResult(status="error", message=_message(e))
    finally:
        conn.close()
    # Blobs are not JSON: show their size (the seeded tables have none; a query could still build one).
    rows = [[f"<{len(v)} bytes>" if isinstance(v, bytes) else v for v in row] for row in rows]
    return QueryResult(status="ok", columns=columns, rows=rows[:max_rows], row_count=min(len(rows), max_rows),
                       truncated=len(rows) > max_rows)


def _message(error: sqlite3.Error) -> str:
    text = str(error)
    if text == "interrupted":
        return f"query stopped after {TIMEOUT_S:g} s: simplify it"
    if "not authorized" in text or "authorization denied" in text:  # the second one comes from VACUUM
        return "not allowed: only read-only SELECT queries are accepted"
    return text
