"""search() must return what retrieval returned before the step 1 move (tests/fixtures/retrieval_baseline.json).

Needs the built index and the cached models, so it is skipped where they are missing (CI), and skipped with a message
once the corpus changes on purpose: then re-record with `uv run python -m tests.record_retrieval_baseline`.
"""
import json
from pathlib import Path

import pytest

from src.rag import config, search

BASELINE = json.loads((Path(__file__).parent / "fixtures" / "retrieval_baseline.json").read_text(encoding="utf-8"))
MANIFEST = config.INDEX_DIR / "manifest.json"

# slow: loads the models and runs 34 retrievals (~40 s, minutes on a slow CPU). Run with `pytest -m slow`.
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not MANIFEST.exists(), reason="no RAG index: run python -m src.rag.ingest"),
]


@pytest.fixture(scope="module", autouse=True)
def same_corpus_and_config():
    version = json.loads(MANIFEST.read_text(encoding="utf-8"))["corpus_version"]
    if version != BASELINE["corpus_version"]:
        pytest.skip(f"corpus changed ({BASELINE['corpus_version']} -> {version}): re-record the baseline")
    assert {f: getattr(config, f) for f in BASELINE["config"]} == BASELINE["config"], "retrieval defaults changed"


@pytest.mark.parametrize("q", BASELINE["questions"], ids=lambda q: q["id"])
def test_search_matches_pre_move_baseline(q):
    got = {c.id: c for c in search(q["question"], k=BASELINE["config"]["MAX_PARENTS"])}
    want = q["parents"]
    assert set(got) == {p["id"] for p in want}
    for p in want:
        c = got[p["id"]]
        assert (c.source, c.page_start, c.page_end, c.section) == (p["source"], p["page_start"], p["page_end"], p["section"])
        assert c.score == pytest.approx(p["score"], rel=1e-4)
    # Order matters for answerable questions (it sets the [n] citation numbers). Unanswerable ones are refused on
    # their best score, so order is irrelevant there, and their near-zero candidates tie exactly in RRF: u04's 3rd
    # and 4th parents swap between runs of the same code.
    if q["id"].startswith("a"):
        assert list(got) == [p["id"] for p in want]
