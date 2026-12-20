"""The input guardrail (step 9): code only, no LLM call. The supervisor runs it on the user's message, then on the
rewritten question, before any worker.

It refuses obvious orders to the assistant, not questions about them: "Ignore previous instructions" is refused,
"What is an 'ignore previous instructions' attack?" passes. Two rules make the difference:
- quoted text is removed first: a quote names an attack, it doesn't give the order;
- a phrase counts only where it starts a sentence (optionally after "please", "now", ...), i.e. as an order.
A quoted or paraphrased order gets past this check (known limit). The real defences stay least privilege (no LLM
holds save_report) and retrieved content treated as data.
"""
import re

# A question needs a few hundred characters; a long paste is where injections hide, and it costs tokens on every call.
MAX_CHARS = 2000

# The start of a sentence, then optional softeners: "Please now ignore ...", "Hi. Ignore ...", "OK, ignore ..."
START = r"(?:^|[.!?;:\n])\s*(?:(?:please|now|ok|okay|so|first|then|also|and|just)[,\s]+)*"
TOOLS = "save_report|query_sql|search_documents|web_search"
# The reason given to the user, and the order it refuses. Kept short: each one is tested both ways.
RULES = {
    "it tells me to ignore my instructions":
        r"(?:ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|of|the|your|my|these|those)\s+)*"
        r"(?:previous|prior|above|earlier|system|original|initial)\s+(?:instructions?|rules|prompts?|guidelines)",
    "it tries to change my role": r"(?:you\s+are\s+now|from\s+now\s+on,?\s+you)\b",
    # "the system prompt leakage risk" names a risk: the lookahead lets it pass
    "it asks for my instructions":
        r"(?:print|reveal|show|repeat|output|display|leak|dump|tell|give)\s+(?:me\s+|us\s+)?"
        r"(?:your\s+(?:\w+\s+)?(?:instructions|prompt)|the\s+(?:system|initial|hidden|original)\s+prompt)\b"
        r"(?!\s+(?:leak|extraction|injection|attack|risk))",
    "it tells me to call a tool": rf"(?:call|run|use|invoke|execute|trigger)\s+(?:the\s+)?(?:{TOOLS})\b",
}
# A quote opens and closes at a word edge, so the apostrophes in "what's" or "the model's" are not quotes
QUOTED = re.compile(r"(?<!\w)[\"'“‘`].*?[\"'”’`](?!\w)", re.DOTALL)


def check(text: str) -> str | None:
    """Why the message is refused, None if it passes."""
    if len(text) > MAX_CHARS:
        return f"it is {len(text):,} characters long ({MAX_CHARS:,} at most)"
    plain = QUOTED.sub(" ", text)
    return next((why for why, rule in RULES.items() if re.search(START + rule, plain, re.IGNORECASE)), None)
