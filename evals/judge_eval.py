"""The real judge on the recorded cases (evals/judge_cases.json), claim by claim against the hand verdicts.

Counts what matters: true claims rejected, false claims approved. One Groq request per case and run
(8 cases: 16 requests with the default 2 runs). Results: evals/results/judge-<date>-<label>.{json,md}.
  uv run python -m evals.judge_eval --label after [--runs 2] [--model openai/gpt-oss-120b]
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


async def judge(llm, model: str, case: dict) -> tuple[dict[str, str], Budget]:
    """Claim text → why the judge (and code's check of it) rejected it. Approved claims are absent."""
    draft, srcs = body(case["draft"]), sources(case)
    reply, budget = await ask(llm, model, Budget(), JUDGE_PROMPT, judge_request(case["question"], draft, srcs))
    if not (review := reply["parsed"]):
        raise RuntimeError(f"no valid Review: {reply['parsing_error']}")
    claims = split_claims(draft)
    return {claims[n - 1].text: p for n, p in judge_problems(review, draft, srcs).items()}, budget


def score(results: list[dict]) -> dict:
    """Per run: true rejected, false approved, must-rejects that passed, lead-ins judged, partly claims."""
    s = {"true_rejected": 0, "false_approved": 0, "must_reject_approved": 0, "wrong_source_named": 0,
         "lead_ins_judged": 0, "partly_rejected": 0, "claims_true": 0, "claims_false": 0}
    for r in results:
        for c in r["claims"]:
            verdict, rejected = c["verdict"], c["judged"] == "rejected"
            if c["judged"] == "not judged":
                continue
            if verdict == "lead-in":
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
                s["wrong_source_named"] += "it is stated in" in c["problem"]
    return s


async def main(model: str, runs: int, label: str) -> None:
    llm, runs_out = structured(chat_model(model), Review), []  # no fallback: it would hide which model judged
    for run in range(1, runs + 1):
        results = []
        for case in CASES:
            rejected, budget = await judge(llm, model, case)
            # A claim the current split_claims no longer sends to the judge (a lead-in, from step 7.5 on): not judged
            sent = {x.text for x in split_claims(body(case["draft"]))}
            claims = [{**c, "judged": "not judged" if c["claim"] not in sent else
                       "rejected" if c["claim"] in rejected else "approved",
                       "problem": rejected.get(c["claim"], "")} for c in case["claims"]]
            results.append({"case": case["name"], "tokens": budget.tokens, "claims": claims})
            print(f"run {run} | {case['name']}: {sum(c['judged'] == 'rejected' for c in claims)} rejected, "
                  f"{budget.tokens:,} tokens", flush=True)
            await asyncio.sleep(60 * budget.tokens / TOKENS_PER_MINUTE)  # stay under the tokens a minute
        runs_out.append({"run": run, "score": score(results), "results": results})
        print(json.dumps(runs_out[-1]["score"]))
    out = HERE / "results" / f"judge-{date.today():%Y%m%d}-{label}"
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"model": model, "label": label, "runs": runs_out},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Judge eval: {label} ({model}, {date.today()})", "",
             "| run | true rejected | false approved | must-reject approved | wrong source named | partly rejected | lead-ins judged |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['run']} | {s['true_rejected']}/{s['claims_true']} | {s['false_approved']}/{s['claims_false']} | "
              f"{s['must_reject_approved']} | {s['wrong_source_named']} | {s['partly_rejected']} | {s['lead_ins_judged']} |"
              for r in runs_out for s in [r["score"]]]
    for r in runs_out:
        lines += ["", f"## Run {r['run']}: wrong verdicts"]
        lines += [f"- {x['case']}: \"{c['claim']}\" (hand: {c['verdict']}, judge: {c['judged']}) {c['problem']}"
                  for x in r["results"] for c in x["claims"]
                  if c["judged"] != "not judged" and c["verdict"] in ("true", "false")
                  and (c["judged"] == "rejected") != (c["verdict"] == "false")]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out}.json and .md")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True, help="before / after")
    parser.add_argument("--model", default=settings.fast_model)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    asyncio.run(main(args.model, args.runs, args.label))
