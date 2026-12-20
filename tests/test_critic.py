"""The critic's checks on their own: what code finds, and how it checks the judge. No LLM."""
import json
from pathlib import Path

import pytest

from src.agents import critic
from src.agents.critic import (
    ClaimCheck,
    Review,
    cited_text,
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
    return Review(checks=[ClaimCheck(claim=n, support=ids, unsupported=u) for n, ids, u in checks], missing=missing)

def test_only_the_judge_can_see_the_bad_citation():
    """The bug behind this step: source 2 is real, so the code checks see nothing wrong with the claim."""
    sources = numbered(BAD["sources"])
    n, claim = next((n, c.text) for n, c in enumerate(split_claims(BAD["draft"]), 1) if "regex" in c.text)
    assert claim not in code_checks(BAD["draft"], sources)
    assert f"{n}. {claim} (cites [2])" in judge_request(BAD["question"], BAD["draft"], sources)
    # a real sentence id does not save it: [2.9] is "Reserve heavier checks ... cheaper deterministic checks ..."
    assert "does not state: regex" in judge_feedback(review((n, ["2.9"], "regex")), BAD["draft"], sources)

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
    good = (1, ["1.1"], ""), (2, ["[2.1]"], "None")
    assert judge_feedback(review(*good), DRAFT, SOURCES) == ""
    invented = judge_feedback(review((1, ["1.9", "x"], ""), good[1]), DRAFT, SOURCES)  # ids that don't exist
    no_ids = judge_feedback(review((1, [], ""), good[1]), DRAFT, SOURCES)
    skipped = judge_feedback(review(good[1]), DRAFT, SOURCES)
    assert invented == no_ids == skipped and '"Validate inputs." [1]: nothing in the cited source' in invented
    # 6a: a claim taken from [2] but citing [1]: the writer is told which source to cite
    wrong_source = judge_feedback(review((1, ["2.1"], ""), good[1]), DRAFT, SOURCES)
    assert '"Validate inputs." [1]: it is stated in [2], not in [1]: cite that source' in wrong_source
    # Rule A (7.5b): an id in a source it does not cite means part of it comes from there (7.5a, case 8 claim 5)
    also = judge_feedback(review((1, ["2.1", "1.1"], ""), good[1]), DRAFT, SOURCES)
    assert '"Validate inputs." [1]: part of it is stated only in [2]: cite it, or remove that part' in also
    assert judge_feedback(review((1, ["2.1", "1.1"], "")), "Validate inputs [1, 2].", SOURCES) == ""
    partly = judge_feedback(review(good[0], (2, ["2.1"], "regex")), DRAFT, SOURCES)
    assert "[2]: the cited source does not state: regex" in partly and "[1]" not in partly
    assert "not addressed: the costs" in judge_feedback(review(*good, missing="the costs"), DRAFT, SOURCES)

def test_sources_are_numbered_by_sentence_and_sql_by_row():
    doc = Source(n=2, kind="document", label="Doc", ref="")
    assert critic.numbered(doc, "First one. Second (a, b)? • Item one.\n• Item two • item three") == [
        ("2.1", "First one."), ("2.2", "Second (a, b)?"), ("2.3", "• Item one."), ("2.4", "• Item two"),
        ("2.5", "• item three")]  # an item with no full stop still ends where the next one starts
    db = Source(n=3, kind="sql", label="Security database", ref="")
    rows = critic.numbered(db, "SELECT id FROM t\n2 rows:\nid | name\nLLM01 | A\nLLM02 | B")
    assert rows == [("", "SELECT id FROM t"), ("", "2 rows:"), ("", "id | name"), ("3.1", "LLM01 | A"), ("3.2", "LLM02 | B")]
    request = judge_request("q", DRAFT, SOURCES)
    assert "[1.2] LLM01 covers filtering." in request and "[2.1] Ask a human — always." in request

def test_a_lead_in_is_not_a_claim():
    draft = "Documented incidents include [1]:\n- Validate inputs [1].\n\nDefense should be: [2]"
    assert [c.text for c in split_claims(draft)] == ["Validate inputs."]

def test_is_quote():
    assert is_quote("Validate … filtering.", "Validate inputs. LLM01 covers filtering.")
    assert not is_quote("", "a") and not is_quote("...", "a") and not is_quote("valid", "Validate inputs")

QUOTES = json.loads((Path(__file__).parent / "fixtures" / "judge_quotes.json").read_text(encoding="utf-8"))

@pytest.mark.parametrize("q", QUOTES["quotes"], ids=lambda q: f"{q['kind']}-{q['trace']}-{q['quote'][:30]}")
def test_recorded_judge_quotes(q):
    """Every recorded judge quote that is not an exact copy: copy slips and stitched sentences pass, claims echoed as
    quotes and quotes from another source fail."""
    assert is_quote(q["quote"], QUOTES["sources"][q["source"]], q["claim"]) == q["accept"]

@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_a_claim_echoed_as_its_own_quote_fails_unless_the_source_says_it_word_for_word(case):
    """The judge sometimes copies the claim instead of the source. Only the SQL list's claims are rows of the table."""
    sources = numbered(case["sources"])
    for claim in split_claims(case["draft"]):
        assert is_quote(claim.text, cited_text(claim, sources), claim.text) == case["name"].startswith("SQL list")

def test_a_fact_added_to_a_near_copy_fails():
    """The 4b bug as a quote: 15 of 17 words are the source's, but "with regex" comes from the claim."""
    source = numbered(CASES[1]["sources"])[1][1]
    claim = "Validate tool arguments with regex and enforce the caller's permissions outside the model."
    copy = "Validate proposed tool arguments and enforce the caller's permissions in execution code outside the model."
    assert is_quote(copy, source, claim)
    assert not is_quote(copy.replace("arguments", "arguments with regex"), source, claim)
    assert is_quote(copy.replace("arguments", "arguments with regex"), source, "")  # the claim is what makes it fail

@pytest.mark.parametrize("quote, passes", [
    ("should be treated as a security boundary", False),  # drops the negation
    ("A guardrail LLM should not be treated as a security boundary", True),
    ("A guardrail LLM should not be treated as a boundary on its own", True),  # drops "security": no negation
    ("A guardrail LLM should never be treated as a security boundary on its own", True),  # same meaning: not flipped
])
def test_a_quote_that_drops_a_negation_fails(quote, passes):
    source = "A guardrail LLM should not be treated as a security boundary on its own."
    assert is_quote(quote, source, "Guardrails are a security boundary.") == passes

# --- The judge's objections, checked in code (6c) ---

P13 = ("Apply the controls below as defense-in-depth, since no single control is sufficient. Others bound the blast "
       "radius once injection succeeds. Prompt injection is intrinsic to current generative AI: so no reliable "
       "prevention mechanism exists today. Validate proposed tool arguments and enforce the caller's permissions in "
       "execution code outside the model. It should not be treated as a security boundary.")

@pytest.mark.parametrize("unsupported, dropped", [
    # Replayed on every recorded judge call: these 2 were the only objections dropped, both wrong
    ("the source mentions validation but does not explicitly say \u201coutside the model.\u201d", True),
    ('does not explicitly say "in execution code"', True),
    # 6c Q4: 3 of its 4 facts are in the source, "bounding the blast radius" is not word for word: kept
    (("does not state that prevention is \u201cintrinsic to current generative AI\u201d or \u201cno reliable prevention "
     "mechanism exists today.\u201d It also does not mention \u201cdefense\u2011in\u2011depth\u201d or \u201cbounding the "
     "blast radius\u201d"), False),
    ("does not mention \u201cdefense\u2011in\u2011depth\u201d", True),
    ('"should be treated as a security boundary"', False),  # the negation rule: the source says "should not be"
    ('"in depth"', False),  # under 3 words: not checked, kept
    ("regex, policy filters", False),  # a list with no quotes: each item must be in the source
    ("the recommendation itself, which the incidents do not give", False),
    ("", False),
])
def test_an_objection_is_dropped_only_when_the_source_states_every_fact_it_names(unsupported, dropped):
    assert critic.stated(unsupported, P13, "claim") == dropped

def test_a_dropped_objection_still_needs_a_sentence_id():
    sources = [(Source(n=1, kind="document", label="OWASP", ref="p8"), P13)]
    draft = "Apply the controls as defense-in-depth [1]."
    objection = 'does not mention "defense-in-depth"'
    good = Review(checks=[ClaimCheck(claim=1, support=["1.1"], unsupported=objection)], missing="")
    bad = good.model_copy(update={"checks": [good.checks[0].model_copy(update={"support": []})]})
    assert critic.judge_feedback(good, draft, sources) == ""
    assert "nothing in the cited source was found to support it" in critic.judge_feedback(bad, draft, sources)


# --- Rule B (7.5b): an objection that only repeats the claim ---

@pytest.mark.parametrize("ids, unsupported, rejected", [
    # 7.5a case 2: the judge restated the whole (true) claim; its id is in the cited source, so the ids decide
    (["1.1"], "The claim states that you must validate inputs; the source does not say it explicitly.", False),
    ([], "The claim states that you must validate inputs.", True),  # no id: nothing found
    (["2.1"], "The claim states that you must validate inputs.", True),  # an id, but in a source it does not cite
    # 7.5a case 8 claim 2: a false claim restated whole, with no id: still rejected
    (["1.1"], "inputs", True),  # a named fact: the objection stands, ids or not
])
def test_an_objection_that_only_repeats_the_claim_lets_the_ids_decide(ids, unsupported, rejected):
    assert bool(judge_feedback(review((1, ids, unsupported)), "You must validate inputs [1].", SOURCES)) == rejected

def test_repeats_needs_nearly_all_the_claims_words():
    claim = "one two three four five six seven eight nine ten"
    assert critic.repeats("The claim says one two three four five six seven eight nine.", claim)  # 9/10
    assert not critic.repeats("one two three four five six seven eight", claim)  # 8/10

# --- Dropping rejected claims (7.5b) ---

def test_drop_claims_keeps_the_rest_and_its_citations():
    draft = ("# Title\n\n## Defenses\nValidate inputs. Ask a human [1]. Log it [2].\n\n"
             "## Incidents\nKnown cases:\n- Case A [1].\n- Case B [2].\n\n## Other\n- Only this [1].\n\nEnd [2].")
    names = [c.text for c in split_claims(draft)]
    assert names == ["Validate inputs.", "Ask a human.", "Log it.", "Case A.", "Case B.", "Only this.", "End."]
    # "Validate inputs." read its line's [1, 2] (split_claims): the judge approved it with those, so it keeps them
    assert critic.drop_claims(draft, {2}).splitlines()[3] == "Validate inputs [1, 2]. Log it [2]."
    # it keeps them even when [1] is still on the line: what is left would read only [1]
    assert critic.drop_claims(draft, {3}).splitlines()[3] == "Validate inputs [1, 2]. Ask a human [1]."
    # a sentence with its own citation needs nothing more
    assert critic.drop_claims(draft, {1}).splitlines()[3] == "Ask a human [1]. Log it [2]."
    # the empty bullets go, then the lead-in whose list is gone, then the heading left empty; the next heading stays
    defenses = "# Title\n\n## Defenses\nValidate inputs. Ask a human [1]. Log it [2].\n\n"
    assert critic.drop_claims(draft, {4, 5}) == defenses + "## Other\n- Only this [1].\n\nEnd [2]."
    assert critic.drop_claims(draft, {4, 5, 6}) == defenses + "## Other\n\nEnd [2]."  # "End" is still under Other
    assert critic.drop_claims(draft, {4, 5, 6, 7}) == defenses.strip()
    assert critic.drop_claims(draft, set()) == draft
    assert critic.drop_claims("# Title\n\nOnly [1].", {1}) == "# Title"  # the title stays, even alone

def test_drop_claims_keeps_a_lead_in_with_items_left_and_a_paragraph_lead_in():
    draft = "Known cases:\n- Case A [1].\n- Case B [2].\n\nIn short:\n\nThe end [1]."
    assert critic.drop_claims(draft, {1}) == "Known cases:\n- Case B [2].\n\nIn short:\n\nThe end [1]."

def test_drop_claims_drops_a_table_whole():
    """A table is one claim line (join_tables): a rejected row takes the table with it (shortcut in drop_claims)."""
    draft = "Before [1].\n| a | b |\n|---|---|\n| x | y [1] |\nAfter [2]."
    assert [c.text for c in split_claims(draft)][1:] != [] and critic.drop_claims(draft, {2}) == "Before [1].\nAfter [2]."

FOUR = "A one [1]. B two [1]. C three [2]. D four [2]."

@pytest.mark.parametrize("bad, kept", [
    ({1}, "B two [1]. C three [2]. D four [2]."),
    ({1, 3}, "B two [1]. D four [2]."),  # exactly half kept: dropped
    ({1, 2, 3}, None),  # fewer than half: rejected whole, as before 7.5b
    ({1, 2, 3, 4}, None),
])
def test_trim_keeps_at_least_half(bad, kept):
    checks = [(n, [] if n in bad else [f"{1 + (n > 2)}.1"], "") for n in range(1, 5)]
    sources = numbered([("Doc A", "Text one."), ("Doc B", "Text two.")])
    cut = critic.trim(review(*checks), FOUR, sources)
    assert (cut and cut[0]) == kept
    if cut:
        assert len(cut[1]) == len(bad) and all("nothing in the cited source" in x for x in cut[1])

def test_trim_turns_missing_into_a_not_covered_line():
    text, dropped = critic.trim(review((1, ["1.1"], ""), (2, ["2.1"], ""), missing="the costs"), DRAFT, SOURCES)
    assert dropped == [] and text == "Validate inputs [1]. Ask a human [2].\n\nNot covered by the sources: the costs"

def test_trim_maps_the_judges_numbers_to_the_draft():
    """A heading with a citation is a claim of the draft but not of the report's body the judge saw."""
    from src.agents.report import body
    draft = "# Title [1]\nValidate inputs [1]. Ask a human [2]."
    assert critic.trim(review((1, [], ""), (2, ["2.1"], "")), draft, SOURCES, body)[0] == "# Title [1]\nAsk a human [2]."

def test_trim_gives_up_when_the_result_does_not_read_as_the_kept_claims():
    """A table is dropped whole (shortcut): with one of its two claims approved, the kept claims don't match."""
    draft = "| x | Validate inputs. Ask a human [1] |\n|---|---|\nLog it [2]."
    assert len(split_claims(draft)) == 3
    assert critic.trim(review((1, [], ""), (2, ["1.1"], ""), (3, ["2.1"], "")), draft, SOURCES) is None

def test_left_out():
    assert critic.left_out(1) == "1 claim was left out because the checks could not verify it."
    assert critic.left_out(3) == "3 claims were left out because the checks could not verify them."


# Step 8 fix: dates in web claims. A web source's text starts with its title and "Published <date>.", as in
# research.numbered_sources; this page also prints its own date in its text (a byline), like ZNova in live run 1.
WEB = [(Source(n=1, kind="web", label="ZNova", ref="u1", published="Fri, 30 Oct 2026 11:00:00 GMT"),
        "ZNova. Published Fri, 30 Oct 2026 11:00:00 GMT. AI · 30 Oct 2026 · The attack was reproduced on August 19, 2026."),
       (Source(n=2, kind="document", label="Doc", ref="d"), "The patch shipped on 3 March 2026."),
       (Source(n=3, kind="web", label="News", ref="u3", published="2026-08-19"), "News. Published 2026-08-19. Grok was hit.")]

@pytest.mark.parametrize(("text", "day"), [
    ("19 Oct 2026", (10, 19, 2026)), ("October 19, 2026", (10, 19, 2026)), ("2026-10-19", (10, 19, 2026)),
    ("19th October 2026", (10, 19, 2026)), ("October 19th", (10, 19, None)), ("the 1st of Sept.", (9, 1, None)),
    ("May 10 2026", (5, 10, 2026)), ("Fri, 31 Oct 2026 11:00:00 GMT", (10, 31, 2026)), ("19\u202fAug\u202f2026", (8, 19, 2026)),
])
def test_dates_are_read_in_every_format(text, day):
    assert [d for *_, d in critic.dates(text)] == [day]

@pytest.mark.parametrize("text", ["Late June 2026", "May 2026: the same month", "20 attempts since June", "they may 5"])
def test_month_and_year_alone_is_not_a_date(text):
    assert critic.dates(text) == []

@pytest.mark.parametrize(("draft", "problem"), [
    ("The attack was reproduced on 19 August 2026 [1].", ""),  # an event date the page's text states
    ("It was reproduced on Aug 19th [1].", ""),  # no year: day and month decide
    ("It was reproduced on 2026-08-19 [1].", ""),  # another format than the page's
    ("LLM02 was reproduced on 19 August 2026 [1].", "llm02 is not in the cited source"),  # the rest is still checked
    ("The patch shipped on 3 March 2026 [1][2].", ""),  # in a cited source that is not the web page
    ("Grok was hit, reported on 19 August 2026 [3].", ""),  # the page's own date, written as its date
    ("ZNova published this on 30 Oct 2026 [1].", ""),
    ("The article was published by Wired on 30 Oct 2026 [1].", ""),  # "published" 4 words before the date
    ("It was published by Wired staff on 30 Oct 2026 [1].", ""),  # 5 words before: the limit
    ("It was published by the Wired team on 30 Oct 2026 [1].", "was published, not the date of an event"),  # 6 words
    ("On 30 Oct 2026 Manus was attacked [1].", "is the date [1] was published, not the date of an event"),  # a byline
    ("Grok was hit on 19 August 2026 [3].", "is the date [3] was published"),
    ("On 30 Oct 2026 Manus was attacked, as reported [1].", "was published, not the date"),  # the word must come first
    ("On 19 Oct 2026 Grok was attacked [1].", "the date 19 Oct 2026 is not in the cited source"),
    ("The attack was reproduced on 19 August 2025 [1].", "the date 19 August 2025 is not in the cited source"),
    ("The patch shipped on 3 March 2026 [1].", "the date 3 March 2026 is not in the cited source"),  # [2] holds it
    ("The patch shipped on 9 May 2026 [2].", ""),  # documents only: not checked (identifiers are, above)
    ("Grok was attacked in October 2026 [1].", ""),  # month and year: not checked
])
def test_dates_in_web_claims(draft, problem):
    found = code_checks(draft, WEB)
    assert problem in found if problem else found == ""

def test_the_dates_of_the_recorded_web_runs():
    """Replay of step 8's live runs 1-3: the check rejects exactly the 6 run 1 claims whose date is wrong (hand
    verdicts in evals/recorded_cases.json): 19 Oct for August 19, and 5 publication dates written as event dates."""
    cases = json.loads((Path(__file__).parents[1] / "evals" / "recorded_cases.json").read_text(encoding="utf-8"))
    rejected = {}
    for c in cases[5:8]:
        sources = [(Source(n=int(s["n"]), kind=s["kind"], label=s["label"], ref=s["ref"], published=s["published"]),
                    s["text"]) for s in c["sources"]]
        rejected[c["trace_id"]] = [k for k, claim in enumerate(split_claims(c["answer"]), 1)
                                   if critic.date_problems(claim, sources)]
    assert rejected == {"08feda8e68fbc494ebd5d60972a3b3a6": [6, 7, 8, 9, 10, 11],
                        "87f6c147e192d698394c1a89a3a91b97": [], "54168ae51b16da56ce1e3264f31abbc4": []}
