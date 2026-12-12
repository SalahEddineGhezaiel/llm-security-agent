"""Extract Appendix A of the OWASP LLM Top 10 2026 PDF into seed/framework_mappings.csv.

One-off: `python -m src.data.extract_mappings`. Re-run only if the PDF changes, then review the CSV diff. The database
is built from the CSV (src/data/seed.py), never from the PDF, and tests/test_seed_data.py checks the CSV against the
PDF's coverage matrix and mark counts.

How it reads the PDF: PyMuPDF's find_tables() gives each cell's box, and the text is read inside that box (the table
extractor's own text drops the spaces between words). A row whose risk cell is empty belongs to the risk above; a row
with no ●/○ in its element cell continues the row above (a cell split by a page break).
"""
import csv
import re
from pathlib import Path

import pymupdf

from src.data.seed import SEED_DIR
from src.rag.config import RAW_DIR

PDF = RAW_DIR / "owasp-llm-top10-2026.pdf"
OUT = SEED_DIR / "framework_mappings.csv"
PAGES = range(59, 105)  # the nine framework sections; page 58 is the coverage matrix, 105 the version table

# Section heading (start of its text block) -> our framework code, and how its element cell splits into id + name.
FRAMEWORKS = {
    "OWASP Top 10 for Agentic Applications (ASI)": ("ASI", r"(ASI\d+) — (.+)"),
    "OWASP GenAI Data Security 2026 (DSGAI)": ("DSGAI", r"(DSGAI\d+) — (.+)"),
    "MITRE ATLAS": ("ATLAS", r"(AML\.TA\d+) (.+)"),
    "MITRE ATT&CK": ("ATT&CK", r"(TA\d+) (.+)"),
    "MITRE CWE": ("CWE", r"(CWE-\d+) (.+)"),
    "NIST AI 600-1": ("NIST-600-1", None),  # risk categories have no ids
    "NIST AI RMF": ("NIST-RMF", r"((?:GOVERN|MAP|MEASURE|MANAGE) \d+) \((.+)\)"),
    "CSA AI Controls Matrix (AICM)": ("AICM", r"([A-Z&]{2,4}) (.+)"),
    "OWASP AIVSS": ("AIVSS", r"(AIVSS-\d+) (.+)"),
}
LEVELS = {"●": "primary", "○": "supporting"}
FIELDS = ["risk_id", "framework", "element_id", "element_name", "level", "relevance", "page"]


def clean(text: str) -> str:
    """Join a cell's lines: a line ending in '-' is a compound word broken by the layout ('system-' + 'prompt')."""
    text = re.sub(r"-\n(?=\S)", "-", text.strip())
    text = " ".join(text.split())
    return re.sub(r" ([,.;:)])", r"\1", text).replace("( ", "(")  # stray spaces the PDF puts before punctuation


def cell_text(page: pymupdf.Page, box) -> str:
    return clean(page.get_text("text", clip=box)) if box else ""


def headings(page: pymupdf.Page) -> list[tuple[float, str]]:
    """(top y, framework code) of each framework heading on the page."""
    found = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        for prefix, (code, _) in FRAMEWORKS.items():
            if " ".join(text.split()).startswith(prefix):
                found.append((y0, code))
    return found


def extract(pdf: Path = PDF) -> list[dict]:
    doc = pymupdf.open(pdf)
    rows: list[dict] = []
    framework = risk = None
    for number in PAGES:
        page = doc[number - 1]
        heads = headings(page)
        for table in page.find_tables().tables:
            if number == 59 and table.col_count == 30:
                continue  # end of the coverage matrix (risk x 9 frameworks), read by tests/test_seed_data.py
            if table.col_count != 9:  # Risk | Element | Relevance, each 3 grid columns wide
                raise ValueError(f"page {number}: unexpected table with {table.col_count} columns")
            # The framework is the last heading above this table, else the one carried over from the previous page.
            above = [code for y, code in heads if y < table.bbox[1]]
            framework = above[-1] if above else framework
            pattern = FRAMEWORKS_BY_CODE[framework]
            for r in table.rows:
                risk_cell, element, relevance = (cell_text(page, r.cells[i]) for i in (0, 3, 6))
                if risk_cell == "Risk" or not (risk_cell or element or relevance):
                    continue  # header row repeated on each page, or a spacer row
                if risk_cell:
                    match = re.match(r"LLM(\d{2})", risk_cell.replace(" ", ""))
                    if not match:
                        raise ValueError(f"page {number}: unexpected risk cell {risk_cell!r}")
                    risk = f"LLM{match[1]}"
                if element[:1] in LEVELS:
                    rows.append(_row(risk, framework, pattern, element, relevance, number))
                elif element or relevance:  # continuation of the row above, split by a page break
                    prev = rows[-1]
                    if element:
                        prev.update(_split(pattern, f"{prev['_element']} {element}", number))
                        prev["_element"] = f"{prev['_element']} {element}"
                    prev["relevance"] = f"{prev['relevance']} {relevance}".strip()
    for r in rows:
        del r["_element"]
    return rows


FRAMEWORKS_BY_CODE = {code: pattern for code, pattern in FRAMEWORKS.values()}


def _split(pattern: str | None, element: str, page: int) -> dict:
    if pattern is None:
        return {"element_id": "", "element_name": element}
    match = re.fullmatch(pattern, element)
    if not match:
        raise ValueError(f"page {page}: element {element!r} does not match {pattern!r}")
    return {"element_id": match[1], "element_name": match[2]}


def _row(risk, framework, pattern, element, relevance, page) -> dict:
    name = element[1:].strip()
    return {"risk_id": risk, "framework": framework, **_split(pattern, name, page), "level": LEVELS[element[0]],
            "relevance": relevance, "page": page, "_element": name}


if __name__ == "__main__":
    rows = extract()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} mappings -> {OUT}")
