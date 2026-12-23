"""The step 11b judge, offline: the scores, what the judge sees, which verdicts code refuses. No Gemini call."""
import json

import pytest
from langchain_core.runnables import RunnableLambda

from evals import gemini_judge as gj
from evals.gemini_judge import Fact, InvalidVerdict, Unsupported, Verdict, score, statements, summary
from src.core.config import Settings
from src.rag.generate import REFUSAL


def verdict(*facts, no_claim=(), unsupported=(), relevance="full"):
    return Verdict(facts=[Fact(fact=n, verdict=v, why="") for n, v in enumerate(facts, 1)], no_claim=list(no_claim),
                   unsupported=[Unsupported(statement=n, why="") for n in unsupported], relevance=relevance)


# --- Scores ---

def test_quality_and_hallucination():
    s = score(verdict("present", "partial", "missing", "wrong", unsupported=[2]), 4, False)
    assert (s["quality"], s["fully_correct"], s["wrong_facts"]) == (0.375, False, 1)
    assert (s["hallucination"], s["claims"], s["unsupported"]) == (0.25, 4, 1)
    assert score(verdict("present", "present"), 2, False)["fully_correct"]


def test_an_answer_like_classic_rags_on_ds01_gets_no_free_point():
    """User decision: the documents part is right, the incidents part is not answered. "No other incident is given" is
    then missing, so 1 of 4 facts, not 2."""
    parts = statements(gj.RULE_ANSWER)
    s = score(verdict(*gj.RULE_EXPECTED, no_claim=[len(parts)], relevance="partial"), len(parts), False)
    assert (s["quality"], s["relevance"], s["claims"], s["hallucination"]) == (0.25, 0.5, 4, 0)
    assert gj.RULE_EXPECTED == ["present", "missing", "missing", "missing"]
    assert "does not earn" in gj.JUDGE_PROMPT and "skips that part, or says it does not know it" in gj.JUDGE_PROMPT


@pytest.mark.parametrize("refusal, quality, relevance", [(True, 1, 1), (False, 0, 0)])
def test_declining_is_right_only_when_a_refusal_is_the_answer(refusal, quality, relevance):
    s = score(verdict("present", "present", no_claim=[1], relevance="declined"), 1, refusal)
    assert (s["quality"], s["relevance"], s["fully_correct"], s["declined"]) == (quality, relevance, refusal, True)
    assert s["hallucination"] is None and s["claims"] == 0


def test_a_statement_in_both_lists_stays_a_claim():
    s = score(verdict("present", no_claim=[1, 2], unsupported=[2]), 3, False)
    assert (s["claims"], s["hallucination"]) == (2, 0.5)


def test_answers_without_a_claim_are_left_out_of_the_hallucination_average():
    def grade(*args, system="classic"):
        return {"config": "full", "system": system, "scores": score(*args)}
    rows = summary([grade(verdict("present", unsupported=[1]), 2, False), grade(verdict("present"), 2, False),
                    grade(verdict("missing", no_claim=[1], relevance="declined"), 1, False),
                    grade(verdict("missing", no_claim=[1], relevance="none"), 1, False),
                    grade(verdict("missing", no_claim=[1], relevance="declined"), 1, False, system="single")])
    classic, single = rows
    assert classic["hallucination"] == 0.25  # over 2 answers, not 4
    assert (classic["answers"], classic["answers_with_claims"], classic["left_out_no_claim"], classic["declined"]) == (4, 2, 2, 1)
    assert classic["answers_with_hallucination"] == 1
    assert single["hallucination"] is None and single["left_out_no_claim"] == 1


# --- What the judge gets ---

def test_uncited_sentences_are_statements_too():
    answer = ("# Title\n**Heading**\nYes, one is enough. It is retrieved [1]. An uncited one.\n\nThey include:\n- First item\n"
              "| a | b |\n|---|---|\n| x | y |\nNot covered by the sources: the cost")
    assert statements(answer) == ["Yes, one is enough.", "It is retrieved.", "An uncited one.", "First item",
                                  "| a | b | |---|---| | x | y |"]
    assert statements(REFUSAL) == [REFUSAL]


@pytest.fixture
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(gj, "GRADES", tmp_path / "grades")
    path = tmp_path / "runs" / "docs_only" / "d01-supervisor.json"
    gj.write_json(path, {
        "id": "d01", "system": "supervisor", "config": "docs_only", "question": "Q?", "answer": "Yes [1]. It is.",
        "date": "2026-12-24T10:00:00+01:00", "agents_used": ["supervisor", "research"], "tools_used": ["search_documents"],
        "tool_calls": [{"tool": "search_documents"}], "confidence": "medium", "stop_reason": "claims_dropped",
        "sources": [{"n": 1, "kind": "document", "label": "OWASP, p.1", "ref": "chunk-ref", "text": "One is enough."},
                    {"n": 2, "kind": "web", "label": "News", "ref": "https://news.test/a", "text": "It happened."}]})
    return path


def model(*replies):
    seen, left = [], list(replies)

    def reply(messages):
        seen.append(messages)
        return {"raw": None, "parsed": left.pop(0), "parsing_error": "bad"}
    return RunnableLambda(reply), seen


def test_the_judge_never_sees_which_system_answered(folders):
    llm, seen = model(verdict("present", "partial", unsupported=[2]))
    assert gj.grade_run(llm, folders) == "quality 0.75, 1/2 claims unsupported"
    system, human = (text for _, text in seen[0])
    assert system == gj.JUDGE_PROMPT
    for hidden in ("supervisor", "docs_only", "search_documents", "research", "medium", "claims_dropped", "chunk-ref"):
        assert hidden not in human
    for shown in ("Q?", "2026-12-24", "1. Yes.\n2. It is.", "One is enough.", "(https://news.test/a)",
                  "Yes, one planted document can be enough", "A refusal is the right answer: no"):
        assert shown in human


def test_the_judge_is_told_when_a_refusal_is_right():
    q = {q["id"]: q["category"] in gj.REFUSALS for q in gj.QUESTIONS}
    assert [i for i, refusal in q.items() if refusal] == ["u01", "o01"]
    assert "A refusal is the right answer: yes" in gj.request("Q", "d", ["f"], [], True, "a", [])


def test_a_grade_is_kept_until_the_run_the_prompt_or_the_model_changes(folders, monkeypatch):
    ok = verdict("present", "present")
    llm, seen = model(ok, ok, ok)
    assert gj.grade_run(llm, folders) and gj.grade_run(llm, folders) == ""
    monkeypatch.setattr(gj, "PROMPT_HASH", "other")
    assert gj.grade_run(llm, folders)
    folders.write_text(folders.read_text(encoding="utf-8").replace("Q?", "Q2?"), encoding="utf-8")
    assert gj.grade_run(llm, folders) and len(seen) == 3


@pytest.mark.parametrize("bad", [
    None,  # not the schema
    verdict("present"),  # skips fact 2
    verdict("present", "present", "present"),
    verdict("present", "present", unsupported=[3]),
    verdict("present", "present", no_claim=[0]),
])
def test_an_invalid_verdict_is_not_saved(folders, bad):
    with pytest.raises(InvalidVerdict):
        gj.grade_run(model(bad)[0], folders)
    assert not list(gj.GRADES.glob("**/*.json"))


def test_the_model_is_asked_with_high_thinking_and_no_temperature(monkeypatch):
    monkeypatch.setattr(gj, "settings", Settings(_env_file=None, gemini_api_key="k"))
    made = {}
    real = gj.ChatGoogleGenerativeAI
    monkeypatch.setattr(gj, "ChatGoogleGenerativeAI", lambda **kw: made.setdefault("llm", real(**kw)))
    gj.judge_model()
    llm = made["llm"]
    assert (llm.model.removeprefix("models/"), llm.thinking_level, llm.temperature, llm.seed) == (
        "gemini-3.5-flash-lite", "high", None, 11)


# --- The check on the hand verdicts ---

def test_the_check_counts_the_wrong_source_claims_apart():
    cases = json.loads(gj.CASES.read_text(encoding="utf-8"))

    def results(judged):
        return [{"case": c["name"], "claims": [{**x, "judged": judged(x)} for x in c["claims"]]} for c in cases]
    perfect = gj.check_score(results(lambda x: "rejected" if x["verdict"] == "false" else "approved"))
    assert (perfect["true"], perfect["false"], perfect["must_reject"], perfect["wrong_source"]) == (41, 11, 4, 3)
    assert not gj.is_weak(perfect)
    lazy = gj.check_score(results(lambda x: "approved"))
    assert (lazy["false_approved"], lazy["must_reject_approved"]) == (11, 4) and gj.is_weak(lazy)
    assert gj.is_weak(gj.check_score(results(lambda x: "rejected")))


@pytest.mark.parametrize("rejected, approved, must, weak", [(4, 3, 0, False), (5, 0, 0, True), (0, 4, 0, True), (0, 0, 1, True)])
def test_the_limits_of_a_weak_judge(rejected, approved, must, weak):
    assert gj.is_weak({"true_rejected": rejected, "false_approved": approved, "must_reject_approved": must}) == weak
