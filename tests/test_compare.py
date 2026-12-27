"""The comparison's corrections and tables (step 11b-2). No API call."""
import pytest

from evals import compare

VERDICT = {"facts": [{"fact": 1, "verdict": "missing", "why": ""}, {"fact": 2, "verdict": "present", "why": ""}],
           "no_claim": [1], "unsupported": [{"statement": 2, "why": ""}], "relevance": "full"}


def change(kind, n, new):
    return {"run": "full/x", "kind": kind, "n": n, "corrected": new, "reason": "why"}


def test_a_correction_changes_only_its_own_verdict_and_never_the_judges():
    v = compare.corrected(VERDICT, [change("fact", 1, "partial"), change("statement", 1, "supported"),
                                    change("statement", 2, "no_claim"), change("statement", 3, "unsupported")])
    assert [f.verdict for f in v.facts] == ["partial", "present"]
    assert (v.no_claim, [u.statement for u in v.unsupported]) == ([2], [3])
    assert VERDICT["no_claim"] == [1] and VERDICT["facts"][0]["verdict"] == "missing"


def test_a_correction_that_changes_nothing_is_an_error():
    with pytest.raises(ValueError, match="already said"):
        compare.corrected(VERDICT, [change("fact", 2, "present")])


def test_every_correction_has_a_reason_and_is_made_once():
    changes = compare.CORRECTIONS["corrections"]
    assert all(c["reason"] for c in changes)
    assert len({(c["run"], c["kind"], c["n"]) for c in changes}) == len(changes)


def test_the_saved_tables_match_the_runs_the_grades_and_the_corrections():
    rows = compare.load()
    assert len(rows) == 59
    assert compare.report(rows) == (compare.RESULTS / "tables.md").read_text(encoding="utf-8")


def test_documents_only_compares_the_same_7_questions():
    ids = [sorted(r["id"] for r in g) for g in compare.docs_only(compare.load())]
    assert ids[0] == ids[1] == ids[2] == sorted(q["id"] for q in compare.QUESTIONS if q["docs_only"])


def test_a_worker_that_never_called_its_tool_is_a_routing_miss():
    assert compare.routing({"id": "t01", "tools": ["search_documents"]}) == (False, set())
    assert compare.routing({"id": "w02", "tools": ["web_search", "search_documents"]}) == (True, {"search_documents"})
