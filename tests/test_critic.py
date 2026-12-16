"""The critic's checks on their own: what code finds, and how it checks the judge. No LLM."""
import json
from pathlib import Path

import pytest

from src.agents.critic import (
    ClaimCheck,
    Review,
    code_checks,
    is_quote,
    join_tables,
    judge_feedback,
    judge_request,
    split_claims,
)
from src.agents.state import Source
from src.rag.generate import check_citations

CASES = json.loads((Path(__file__).parent / "fixtures" / "critic_cases.json").read_text(encoding="utf-8"))
BAD = CASES[0]  # the answer of step 4b's question 1: it cites [2] for words that are not in [2]


def numbered(sources):
    return [(Source(n=n, kind="document", label=label, ref=""), text) for n, (label, text) in enumerate(sources, 1)]


SOURCES = numbered([("Doc A, p.3", "Validate inputs. LLM01 covers filtering."), ("Doc B, p.9", "Ask a human — always.")])


def review(*checks, missing=""):
    return Review(checks=[ClaimCheck(claim=n, quote=q, unsupported=u) for n, q, u in checks], missing=missing)


def test_only_the_judge_can_see_the_bad_citation():
    """The bug behind this step: source 2 is real, so the code checks see nothing wrong with the claim."""
    sources = numbered(BAD["sources"])
    n, claim = next((n, c.text) for n, c in enumerate(split_claims(BAD["draft"]), 1) if "regex" in c.text)
    assert claim not in code_checks(BAD["draft"], sources)
    assert f"{n}. {claim} (cites [2])" in judge_request(BAD["question"], BAD["draft"], sources)
    quote = "rely on cheaper deterministic checks for routine traffic"  # a real quote does not save it
    assert "does not state: regex" in judge_feedback(review((n, quote, "regex")), BAD["draft"], sources)


@pytest.mark.parametrize("case", [c for c in CASES if c["approve"]], ids=lambda c: c["name"])
def test_correct_answers_pass_the_code_checks(case):
    assert code_checks(case["draft"], numbered(case["sources"])) == ""


@pytest.mark.parametrize(("draft", "problem"), [
    ("Validate inputs [7].", "[7] is not one of the sources"),
    ("Validate inputs [1].\nThis sentence has no source at all.", "No citation"),
    ("LLM02 covers filtering [1].", "llm02 is not in the cited source"),
    ("LLM01 covers filtering [2].", "llm01 is not in the cited source"),  # it is in [1]
    ("Allow 60 requests [1].", "60 is not in the cited source"),
])
def test_code_checks(draft, problem):
    assert problem in code_checks(draft, SOURCES)
    assert code_checks("LLM01 covers filtering, see page 3 [1]. Ask 1 human [2].", SOURCES) == ""


def test_split_claims():
    draft = "# Title\n- **Validate** inputs (e.g. filters) [1]. Ask a human [2].\nFirst. Both end here [1, 2]."
    assert [(c.text, c.cites) for c in split_claims(draft)] == [
        ("Validate inputs (e.g. filters).", [1]), ("Ask a human.", [2]), ("First.", [1, 2]), ("Both end here.", [1, 2])]


def test_a_table_is_cited_once():
    """Step 4b's question 3 answered with a table whose last row has the citation."""
    draft = "| ID | Title of the incident |\n|---|---|\n| 8 | Google Bard data exfiltration |\n| 18 | Slack AI [1] |"
    assert check_citations(join_tables(draft), 1)["uncited"] == []
    assert [c.cites for c in split_claims(draft)] == [[1]]


def test_saying_what_is_not_covered_needs_no_citation():
    draft = "Validate inputs [1].\n\n**Not covered by the sources:** how much each control costs."
    assert code_checks(draft, SOURCES) == "" and len(split_claims(draft)) == 1
    assert "how much each control costs" in judge_request("q", draft, SOURCES)  # or it would report the part as missing


DRAFT = "Validate inputs [1]. Ask a human [2]."


def test_code_checks_the_judge():
    good = (1, "validate  INPUTS", ""), (2, "Ask a human - always", "None")
    assert judge_feedback(review(*good), DRAFT, SOURCES) == ""
    invented = judge_feedback(review((1, "Always validate inputs", ""), good[1]), DRAFT, SOURCES)
    wrong_source = judge_feedback(review((1, "Ask a human", ""), good[1]), DRAFT, SOURCES)
    skipped = judge_feedback(review(good[1]), DRAFT, SOURCES)
    assert invented == wrong_source == skipped and '"Validate inputs." [1]: nothing in the cited source' in invented
    partly = judge_feedback(review(good[0], (2, "Ask a human", "regex")), DRAFT, SOURCES)
    assert "[2]: the cited source does not state: regex" in partly and "[1]" not in partly
    assert "not addressed: the costs" in judge_feedback(review(*good, missing="the costs"), DRAFT, SOURCES)


def test_is_quote():
    assert is_quote("Validate … filtering.", "Validate inputs. LLM01 covers filtering.")
    assert not is_quote("", "a") and not is_quote("...", "a") and not is_quote("valid", "Validate inputs")
