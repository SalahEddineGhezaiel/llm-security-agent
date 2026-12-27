"""The seed CSVs must match their sources.

framework_mappings.csv is checked against the PDF two ways, both parsed from the page text, independently of the
table extraction in src/data/extract_mappings.py:
- the coverage matrix (pages 58-59): which frameworks map to each risk, and whether primary or only supporting;
- the ●/○ marks in the nine framework sections (pages 59-104): exact row counts per risk, per framework and per level.
"""
import csv
import re
from collections import Counter

import pymupdf
import pytest

from src.data.extract_mappings import PDF
from src.data.query import connect
from src.data.seed import DB_PATH, SEED_DIR, build

MATRIX_COLUMNS = ["ASI", "DSGAI", "ATLAS", "ATT&CK", "CWE", "NIST-600-1", "NIST-RMF", "AICM", "AIVSS"]
RISKS = [f"LLM{i:02d}" for i in range(1, 11)]
# Start of each framework section's heading line in the page text.
HEADINGS = {
    "OWASP Top 10 for Agentic Applications (ASI) —": "ASI",
    "OWASP GenAI Data Security 2026 (DSGAI) —": "DSGAI",
    "MITRE ATLAS — content": "ATLAS",
    "MITRE ATT&CK — v": "ATT&CK",
    "MITRE CWE (Common Weakness Enumeration) —": "CWE",
    "NIST AI 600-1 (Generative AI Profile) —": "NIST-600-1",
    "NIST AI RMF (AI 100-1) —": "NIST-RMF",
    "CSA AI Controls Matrix (AICM) —": "AICM",
    "OWASP AIVSS (AI Vulnerability Scoring System) —": "AIVSS",
}
LEVEL = {"●": "primary", "○": "supporting"}


@pytest.fixture(scope="module")
def pages() -> dict[int, str]:
    doc = pymupdf.open(PDF)
    return {n: doc[n - 1].get_text() for n in range(58, 106)}


@pytest.fixture(scope="module")
def csv_rows() -> list[dict]:
    with (SEED_DIR / "framework_mappings.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def matrix(pages) -> dict[tuple[str, str], str]:
    """(risk, framework) -> '●', '○' or '—' from the coverage matrix."""
    text = pages[58].split("Coverage matrix", 1)[1] + pages[59].split(next(iter(HEADINGS)), 1)[0]
    cells = {}
    for number, marks in re.findall(r"LLM(\d\d)[^●○—]*?((?:[●○—]\s*){9})", text):
        for framework, mark in zip(MATRIX_COLUMNS, marks.split(), strict=True):
            cells[f"LLM{number}", framework] = mark
    return cells


def pdf_mark_counts(pages) -> Counter:
    """(risk, framework, level) -> number of ●/○ marks in the framework sections, i.e. mapping rows."""
    counts = Counter()
    framework = risk = None
    for n in range(59, 105):
        for line in pages[n].splitlines():
            line = line.strip()
            heading = next((code for start, code in HEADINGS.items() if line.startswith(start)), None)
            if heading:
                framework, risk = heading, None
                continue
            if framework is None:
                continue  # coverage matrix, before the first section
            if m := re.match(r"LLM(\d\d)\b", line):
                risk = f"LLM{m[1]}"
            for mark in re.findall("[●○]", line):
                counts[risk, framework, LEVEL[mark]] += 1
    return counts


def csv_counts(rows) -> Counter:
    return Counter((r["risk_id"], r["framework"], r["level"]) for r in rows)


def test_matrix_parsed_completely(pages):
    assert sorted(matrix(pages)) == sorted((r, f) for r in RISKS for f in MATRIX_COLUMNS)


def test_csv_matches_coverage_matrix(pages, csv_rows):
    counts = csv_counts(csv_rows)
    wrong = []
    for (risk, framework), mark in matrix(pages).items():
        primary, supporting = counts[risk, framework, "primary"], counts[risk, framework, "supporting"]
        ok = {"●": primary > 0, "○": primary == 0 and supporting > 0, "—": primary + supporting == 0}[mark]
        if not ok:
            wrong.append(f"{risk} {framework}: matrix {mark}, csv {primary} primary / {supporting} supporting")
    assert not wrong, "\n".join(wrong)


def test_csv_counts_match_pdf_marks(pages, csv_rows):
    pdf, got = pdf_mark_counts(pages), csv_counts(csv_rows)
    assert None not in {k[0] for k in pdf}, "a ●/○ mark before any risk label"

    def total(counts, index):
        out = Counter()
        for key, n in counts.items():
            out[key[index]] += n
        return out

    assert total(got, 0) == total(pdf, 0), "rows per risk"
    assert total(got, 1) == total(pdf, 1), "rows per framework"
    assert got == pdf, "rows per (risk, framework, level)"


def test_csv_has_one_row_per_mapping(csv_rows):
    keys = Counter((r["risk_id"], r["framework"], r["element_id"], r["element_name"]) for r in csv_rows)
    assert [k for k, n in keys.items() if n > 1] == []
    assert all(r["relevance"] and r["element_name"] for r in csv_rows)
    assert {r["element_id"] == "" for r in csv_rows if r["framework"] == "NIST-600-1"} == {True}
    assert all(r["element_id"] for r in csv_rows if r["framework"] != "NIST-600-1")


def test_seed_builds_with_constraints(tmp_path):
    # build() turns foreign keys on, so a bad risk_id or a value outside a CHECK list fails here.
    assert build(tmp_path / "security.db") == {"owasp_llm_risks": 10, "framework_mappings": 331, "incidents": 21}


def test_committed_database_matches_the_seed_files(tmp_path):
    # Content, not bytes: the file header changes with the SQLite version. Fails when a CSV was edited without a rebuild.
    build(tmp_path / "security.db")
    dumps = []
    for path in (DB_PATH, tmp_path / "security.db"):
        conn = connect(path)
        dumps.append(list(conn.iterdump()))
        conn.close()
    assert dumps[0] == dumps[1]
