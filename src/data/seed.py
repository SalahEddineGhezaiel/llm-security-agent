"""Build the SQLite database from schema.sql and the CSV files in seed/: `python -m src.data.seed`.

The CSV files are the source of truth (reviewable in git). The built database is committed next to them (a course
deliverable): run this again and commit the file after editing a CSV. Every run rebuilds it from scratch.
"""
import csv
import os
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent
SCHEMA = HERE / "schema.sql"
SEED_DIR = HERE / "seed"
DB_PATH = HERE / "security.db"
TABLES = ("owasp_llm_risks", "framework_mappings", "incidents")  # parents first, for the foreign keys


def build(db_path: Path = DB_PATH) -> dict[str, int]:
    """Create the database at db_path from the seed files. Returns the row count per table."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        counts = {}
        for table in TABLES:
            with (SEED_DIR / f"{table}.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            cols = list(rows[0])
            # Empty CSV cells mean NULL (framework_mappings.element_id for NIST-600-1).
            values = [[r[c] if r[c] != "" else None for c in cols] for r in rows]
            conn.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", values)
            counts[table] = len(rows)
        conn.commit()
    finally:
        conn.close()
    # Swap in only a complete database: a bad CSV row leaves the previous one in place.
    os.replace(tmp, db_path)
    return counts


if __name__ == "__main__":
    for table, n in build().items():
        print(f"{table}: {n} rows")
    print(f"-> {DB_PATH}")
