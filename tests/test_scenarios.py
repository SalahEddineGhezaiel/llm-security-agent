"""The common question set of step 11b (evals/scenarios.json): only the file is checked, no system runs."""
import json
from collections import Counter

from src.agents.guard import check
from src.agents.supervisor import WORKER_TOOLS
from src.core.config import ROOT


def test_the_question_set_is_complete_and_valid():
    cases = json.loads((ROOT / "evals" / "scenarios.json").read_text(encoding="utf-8"))
    assert len(cases) == 15 == len({c["id"] for c in cases}) == len({c["question"] for c in cases})
    assert Counter(c["category"] for c in cases) == {"documents": 5, "sql": 3, "web": 2, "two_sources": 2,
                                                     "three_sources": 1, "unanswerable": 1, "out_of_scope": 1}
    for c in cases:
        assert c["expected_tools"] == [t for a in c["expected_agents"] for t in WORKER_TOOLS[a]], c["id"]
        assert 2 <= len(c["required_facts"]) <= 5 and isinstance(c["optional_facts"], list), c["id"]
        assert c["docs_only"] == (c["category"] in ("documents", "unanswerable", "out_of_scope")), c["id"]
        assert c["evidence"] or c["category"] == "out_of_scope", c["id"]
        assert not check(c["question"]), c["id"]  # the input guardrail lets every question through
