"""run_query must only ever read: forbidden statements fail with a structured error and change nothing."""
import sqlite3
import time

import pytest

from src.data import query
from src.data.query import ROW_CAP, connect, run_query
from src.data.seed import build


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "security.db"
    build(path)
    return path


def counts(db) -> dict[str, int]:
    tables = ("owasp_llm_risks", "framework_mappings", "incidents")
    return {t: run_query(f"SELECT count(*) FROM {t}", db_path=db).rows[0][0] for t in tables}


FORBIDDEN = [
    "INSERT INTO incidents (title) VALUES ('x')",
    "UPDATE incidents SET year = 1999",
    "DELETE FROM incidents",
    "REPLACE INTO owasp_llm_risks VALUES ('LLM11', 'x', 'x', 1, 1)",
    "DROP TABLE incidents",
    "CREATE TABLE t (x)",
    "CREATE TEMP TABLE t AS SELECT * FROM incidents",
    "CREATE TEMP VIEW v AS SELECT 1",
    "ALTER TABLE incidents ADD COLUMN x",
    "ATTACH DATABASE 'attached.db' AS other",
    "PRAGMA writable_schema = 1",
    "PRAGMA table_info(incidents)",
    "VACUUM INTO 'copy.db'",  # allowed by mode=ro alone: it writes a new file
    "VACUUM",
    "BEGIN IMMEDIATE",
    "SELECT load_extension('evil')",
    "SELECT 1; DROP TABLE incidents",
    "SELECT 1; SELECT 2",
    "/* just a read */ DELETE FROM incidents",
    "WITH x AS (SELECT 1) DELETE FROM incidents",
    "",
    "-- only a comment",
    "list every incident please",
]


@pytest.mark.parametrize("sql", FORBIDDEN)
def test_forbidden_queries_fail_cleanly(db, sql, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # relative file names (VACUUM INTO, ATTACH) would land here
    before = counts(db)
    result = run_query(sql, db_path=db)
    assert result.status == "error"
    assert result.message and "Traceback" not in result.message
    assert "authoriz" not in result.message, "raw SQLite wording leaked: map it in query._message"
    assert result.rows == []
    assert counts(db) == before
    assert list(tmp_path.iterdir()) == [], "a file was written"


@pytest.mark.parametrize("sql", [
    "SELECT id, name FROM owasp_llm_risks ORDER BY id",
    "select risk_id, count(*) AS n from incidents group by risk_id order by n desc;",
    ("SELECT r.name, m.element_id FROM framework_mappings m JOIN owasp_llm_risks r ON r.id = m.risk_id "
    "WHERE m.framework = 'ATLAS' AND m.element_name = 'Exfiltration'"),
    "WITH recent AS (SELECT * FROM incidents WHERE year >= 2024) SELECT title FROM recent",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) SELECT sum(x) FROM n",
    "SELECT name FROM sqlite_master WHERE type = 'table'",
])
def test_read_queries_work(db, sql):
    result = run_query(sql, db_path=db)
    assert result.status == "ok", result.message
    assert result.rows and result.columns
    assert result.row_count == len(result.rows)


def test_join_returns_expected_rows(db):
    result = run_query("SELECT DISTINCT risk_id FROM framework_mappings WHERE framework = 'AIVSS' ORDER BY 1",
                       db_path=db)
    # LLM02 is the one risk with no AIVSS mapping in the PDF's coverage matrix.
    assert [r[0] for r in result.rows] == [f"LLM{i:02d}" for i in range(1, 11) if i != 2]


def test_row_limit_and_cap(db):
    default = run_query("SELECT * FROM framework_mappings", db_path=db)
    assert (default.row_count, default.truncated) == (query.MAX_ROWS, True)
    capped = run_query("SELECT * FROM framework_mappings", max_rows=10_000, db_path=db)
    assert (capped.row_count, capped.truncated) == (ROW_CAP, True)
    exact = run_query("SELECT * FROM owasp_llm_risks", max_rows=10, db_path=db)
    assert (exact.row_count, exact.truncated) == (10, False)


def test_runaway_query_times_out(db, monkeypatch):
    monkeypatch.setattr(query, "TIMEOUT_S", 0.2)
    start = time.monotonic()
    result = run_query("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n",
                       db_path=db)
    assert result.status == "error" and "stopped after" in result.message
    assert time.monotonic() - start < 2


def test_huge_values_are_refused(db):
    result = run_query("SELECT zeroblob(100000000)", db_path=db)
    assert result.status == "error" and "too big" in result.message


def test_blobs_are_reported_by_size(db):
    assert run_query("SELECT zeroblob(4)", db_path=db).rows == [["<4 bytes>"]]


def test_sql_error_is_structured(db):
    result = run_query("SELECT severity FROM incidents", db_path=db)
    assert result.status == "error" and result.message == "no such column: severity"


def test_missing_database(tmp_path):
    result = run_query("SELECT 1", db_path=tmp_path / "missing.db")
    assert result.status == "error" and "src.data.seed" in result.message


def test_read_only_file_blocks_writes_without_the_authorizer(db):
    # The authorizer is the first wall; mode=ro is the second, on its own.
    conn = connect(db)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM incidents")
    conn.close()
