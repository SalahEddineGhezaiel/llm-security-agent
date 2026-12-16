"""Check the real judge on recorded answers (fixtures/critic_cases.json): does it reject the bad citation of step 4b's
question 1 and approve two correct answers? Run it after changing the judge's prompt or model.

Calls Groq once per case and run (6 requests by default):
  uv run python -m tests.check_critic [--model openai/gpt-oss-120b] [--runs 2] [-v]
"""
import argparse
import asyncio
import sys

from src.agents.critic import JUDGE_PROMPT, Review, judge_feedback, judge_request
from src.agents.research import ask, structured
from src.core.budgets import Budget
from src.core.config import settings
from src.core.llm import chat_model
from tests.test_critic import CASES, numbered


async def main(model: str, runs: int, verbose: bool) -> bool:
    ok, budget, llm = True, Budget(), structured(chat_model(model), Review)  # no fallback: it would hide which judged
    for case in CASES:
        sources = numbered(case["sources"])
        for _ in range(runs):
            # Straight to the judge: the code checks would already send the bad answer back, for another reason
            if budget.llm_calls:
                await asyncio.sleep(15)  # about 2K tokens a call, and Groq allows 8K a minute
            user = judge_request(case["question"], case["draft"], sources)
            reply, budget = await ask(llm, model, budget, JUDGE_PROMPT, user)
            feedback = judge_feedback(reply["parsed"], case["draft"], sources)
            right = not feedback if case["approve"] else case["must_mention"] in feedback
            ok &= right
            print(f"{'ok   ' if right else 'WRONG'} {case['name']}: {'rejected' if feedback else 'approved'}")
            if feedback:
                print(feedback)
            if verbose:
                print(reply["parsed"].model_dump_json(indent=1))
    print(f"\n{model}: {budget.llm_calls} calls, {budget.tokens:,} tokens, {budget.seconds:.1f} s "
          f"(+ {budget.rate_limit_wait_s:.0f} s waiting for rate limits)")
    return ok


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=settings.fast_model)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("-v", action="store_true", help="print the judge's full reply")
    args = parser.parse_args()
    sys.exit(0 if asyncio.run(main(args.model, args.runs, args.v)) else 1)
