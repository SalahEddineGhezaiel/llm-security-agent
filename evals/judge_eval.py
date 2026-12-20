"""The real judge on the recorded cases (evals/judge_cases.json), claim by claim against the hand verdicts.

Counts what matters: true claims rejected, false claims approved. One Groq request per case and run
(8 cases: 16 requests with the default 2 runs). Results: evals/results/judge-<date>-<label>.{json,md}.
  uv run python -m evals.judge_eval --label after [--runs 2] [--model openai/gpt-oss-120b]
Replay (no Groq request): the judge's recorded reviews through the current code checks, to measure a code-only rule.
  uv run python -m evals.judge_eval --replay evals/results/judge-20261220-after.json
"""
import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

from src.agents.critic import JUDGE_PROMPT, Review, judge_problems, judge_request, split_claims
from src.agents.report import body
from src.agents.research import ask, structured
from src.agents.state import Source
from src.core.budgets import Budget
from src.core.config import settings
from src.core.llm import chat_model

HERE = Path(__file__).parent
CASES = json.loads((HERE / "judge_cases.json").read_text(encoding="utf-8"))
TOKENS_PER_MINUTE = 8_000  # Groq's free tier, per model


def sources(case: dict) -> list[tuple[Source, str]]:
    return [(Source(n=s["n"], kind=s["kind"], label=s["label"], ref=""), s["text"]) for s in case["sources"]]


async def judge(llm, model: str, case: dict) -> tuple[dict[str, str], Budget, dict, list[str]]:
    """Claim text → why the judge (and code's check of it) rejected it; approved claims are absent. Also the judge's
    raw review and what went wrong on the way: a 400 from strict JSON mode answered by the tool-call fallback
    (`structured`), or a call that failed and was asked again (each is one more Groq request)."""
    draft, srcs = body(case["draft"]), sources(case)
    events = []
    for attempt in range(2):
        try:
            reply, budget = await ask(llm, model, Budget(), JUDGE_PROMPT, judge_request(case["question"], draft, srcs))
        except Exception as e:  # noqa: BLE001  both modes refused: asked once more, as research's RetryPolicy does
            events.append(f"attempt {attempt + 1} failed: {str(e)[:200]}")
            continue
        if reply["raw"].tool_calls:
            events.append("strict JSON refused (400), answered by the tool-call fallback")
        if review := reply["parsed"]:
            claims = split_claims(draft)
            return ({claims[n - 1].text: p for n, p in judge_problems(review, draft, srcs).items()}, budget,
                    review.model_dump(), events)
        events.append(f"attempt {attempt + 1}: no valid Review: {str(reply['parsing_error'])[:200]}")
    raise RuntimeError(f"{case['name']}: {events}")


def score(results: list[dict]) -> dict:
    """Per run, on the clear verdicts only: true rejected, false approved, must-rejects approved, right source named.
    Borderline, partly and lead-in claims are counted apart."""
    s = {"true_rejected": 0, "claims_true": 0, "false_approved": 0, "claims_false": 0, "must_reject_approved": 0,
         "right_source_named": 0, "wrong_source_claims": 0, "borderline_rejected": 0, "borderline": 0,
         "partly_rejected": 0, "lead_ins_judged": 0}
    for r in results:
        for c in r["claims"]:
            verdict, rejected = c["verdict"], c["judged"] == "rejected"
            if c["judged"] == "not judged":
                continue
            if "right_source" in c:
                s["wrong_source_claims"] += 1
                s["right_source_named"] += f"it is stated in [{c['right_source']}]" in c["problem"]
            if c.get("borderline"):
                s["borderline"] += 1
                s["borderline_rejected"] += rejected
            elif verdict == "lead-in":
                s["lead_ins_judged"] += 1
            elif verdict == "partly":
                s["partly_rejected"] += rejected
            elif verdict == "true":
                s["claims_true"] += 1
                s["true_rejected"] += rejected
            else:
                s["claims_false"] += 1
                s["false_approved"] += not rejected
                s["must_reject_approved"] += c.get("must_reject", False) and not rejected
    return s


def judged(case: dict, rejected: dict[str, str]) -> list[dict]:
    """The case's claims with the judge's verdict. A claim the current split_claims no longer sends to the judge (a
    lead-in, from step 7.5 on): not judged."""
    sent = {x.text for x in split_claims(body(case["draft"]))}
    return [{**c, "judged": "not judged" if c["claim"] not in sent else "rejected" if c["claim"] in rejected else "approved",
             "problem": rejected.get(c["claim"], "")} for c in case["claims"]]


def replay(path: Path) -> list[dict]:
    """Each run's score with the current code checks applied to the recorded reviews."""
    cases, scores = {c["name"]: c for c in CASES}, []
    for run in json.loads(path.read_text(encoding="utf-8"))["runs"]:
        results = []
        for x in run["results"]:
            case = cases[x["case"]]
            draft, claims = body(case["draft"]), split_claims(body(case["draft"]))
            problems = judge_problems(Review.model_validate(x["review"]), draft, sources(case))
            results.append({"case": x["case"], "claims": judged(case, {claims[n - 1].text: p for n, p in problems.items()})})
        scores.append({"run": run["run"], "score": score(results), "results": results})
    return scores


async def main(model: str, runs: int, label: str) -> None:
    llm, runs_out = structured(chat_model(model), Review), []  # no fallback: it would hide which model judged
    for run in range(1, runs + 1):
        results = []
        for case in CASES:
            rejected, budget, review, events = await judge(llm, model, case)
            claims = judged(case, rejected)
            results.append({"case": case["name"], "tokens": budget.tokens, "events": events, "review": review,
                            "claims": claims})
            print(f"run {run} | {case['name']}: {sum(c['judged'] == 'rejected' for c in claims)} rejected, "
                  f"{budget.tokens:,} tokens" + "".join(f" | {e}" for e in events), flush=True)
            await asyncio.sleep(60 * budget.tokens / TOKENS_PER_MINUTE)  # stay under the tokens a minute
        runs_out.append({"run": run, "score": score(results), "results": results})
        print(json.dumps(runs_out[-1]["score"]))
    out = HERE / "results" / f"judge-{date.today():%Y%m%d}-{label}"
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"model": model, "label": label, "runs": runs_out},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Judge eval: {label} ({model}, {date.today()})", "",
             "Clear verdicts only in the first four columns; borderline, partly and lead-ins apart.", "",
             ("| run | true rejected | false approved | must-reject approved | right source named | borderline rejected "
             "| partly rejected | lead-ins judged | failed requests |"), "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['run']} | {s['true_rejected']}/{s['claims_true']} | {s['false_approved']}/{s['claims_false']} | "
              f"{s['must_reject_approved']} | {s['right_source_named']}/{s['wrong_source_claims']} | "
              f"{s['borderline_rejected']}/{s['borderline']} | {s['partly_rejected']} | {s['lead_ins_judged']} | "
              f"{sum(len(x['events']) for x in r['results'])} |" for r in runs_out for s in [r["score"]]]
    for r in runs_out:
        lines += ["", f"## Run {r['run']}: wrong verdicts (clear verdicts), then borderline and partly"]
        lines += [f"- {x['case']}: \"{c['claim']}\" (hand: {c['verdict']}{', borderline' if c.get('borderline') else ''}, "
                  f"judge: {c['judged']}) {c['problem']}"
                  for x in r["results"] for c in x["claims"] if c["judged"] != "not judged" and (
                      c.get("borderline") or c["verdict"] == "partly" or (
                          c["verdict"] in ("true", "false") and (c["judged"] == "rejected") != (c["verdict"] == "false")))]
        lines += [f"- request problem, {x['case']}: {e}" for x in r["results"] for e in x["events"]]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out}.json and .md")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", help="before / after")
    parser.add_argument("--replay", type=Path, help="a results JSON: score its recorded reviews with the current code")
    parser.add_argument("--model", default=settings.fast_model)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if args.replay:
        for r in replay(args.replay):
            print(json.dumps({"run": r["run"], **r["score"]}))
            for x in r["results"]:
                for c in x["claims"]:
                    if c["judged"] != "not judged" and (c["judged"] == "rejected") != (c["verdict"] == "false"):
                        print(f"  {x['case'][:30]} | hand {c['verdict']} | {c['judged']} | {c['claim'][:70]}")
        sys.exit()
    if not args.label:
        parser.error("give --label, or --replay")
    asyncio.run(main(args.model, args.runs, args.label))
