# Classic RAG, multi-agent and single agent: analysis

15 questions, one run each, on 3 systems: **classic RAG** (documents only), the **multi-agent** system (a supervisor with Documents, SQL and Web agents) and a **single agent** holding the same 3 tools. All use the same answer model and settings. Gemini graded the answers; then every verdict was checked by hand. All numbers are in [tables.md](tables.md), every correction in [grade_corrections.json](grade_corrections.json).

| 15 questions | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality, 0 to 1 (before correction) | 0.45 (0.43) | 0.62 (0.61) | **0.71** (0.73) |
| Fully correct answers | 5 | **7** | 5 |
| Hallucination rate (before correction) | 14% (2%) | **3%** (0%) | 11% (5%) |
| Declined a question it should answer | 6 | 2 | **0** |
| Average time, waits not counted | **2.4 s** | 13.3 s | 7.7 s |
| Input / output tokens per question | **1,248 / 167** | 17,132 / 1,735 | 14,454 / 1,211 |
| LLM calls per question | **0.9** | 11.5 | 7.6 |

![Quality by type of question](charts/quality_by_category.png)

## What the agents improve

**They reach other sources.** On the 8 questions that need SQL or the web, quality goes from 0.12 (classic RAG) to 0.62 (multi-agent) and 0.69 (single agent). SQL is the clearest gain: 1.00 and 0.89, against 0.08. Most of this gain comes from having the tools: classic RAG has neither the database nor the web, so it could not have answered well.

**The multi-agent system adds fewer unsupported claims:** 3%, against 14% for classic RAG. Its critic, which checks each claim against the sources, probably explains it. But this has a price (next section), and the number rests on few claims: 4 unsupported out of 48, all in one answer.

## What they do not improve

**With the same sources, the agents are not better.** On the 7 documents-only questions, classic RAG and the single agent both score 0.82, and the multi-agent system 0.57. Without the 2 questions where refusing is right, it is 0.80, 0.75 and 0.45. Rewriting the search did not help: on d05, classic RAG searched with the user's own words and found the right passage, while the agents' rewritten searches missed it every time. Hallucination is similar for the 3 systems there (15 to 20%).

**The critic also removes good answers.** On d03 it rejected all 3 drafts, so the multi-agent system refused to answer. On w01 it removed a true claim from the single agent's answer.

## What it costs

Compared with classic RAG, the multi-agent system uses about 13 times more tokens and 5.6 times more time; the single agent 11 times more tokens and 3.2 times more time. On the free Groq plan, the rate limits add a wait of 37 s (multi-agent) and 17 s (single agent) per question. The unanswerable question shows the waste: the 3 systems give the same correct refusal, after 1 call for classic RAG, 9 for the single agent and 22 for the multi-agent system.

![Quality and cost](charts/quality_vs_tokens.png)

## When classic RAG is enough

When the answer is in the documents: same quality or better, 1 LLM call, about 2 seconds. Agents are worth their cost when a question needs live data, a database, or several sources. A cheap improvement would be to try classic RAG first and call the agents only when it declines. We did not test it.

## Multi-agent or single agent?

In this test, **the single agent is the better choice overall**: higher quality (0.71 against 0.62), less time, fewer tokens. The main reason is routing. It used all the needed tools on 14 questions out of 15, the supervisor on 11. The supervisor sent w01 (a web question) to the documents, never called the SQL agent on ds01, and did not finish t01.

The multi-agent system is better on some points: more fully correct answers (7 against 5), fewer unsupported claims, and SQL questions all correct. It also keeps each agent limited to one tool, which matters for security but is not measured here. With 15 questions, a difference of 0.09 does not prove that one architecture is better.

## Four real failures

1. **The right answer, without evidence (classic RAG, d03).** Asked how to defend against poisoning, it gave a good answer and got full marks. But the 4 passages it had read describe only the attacks: 6 statements come from the model's own memory, with citations to passages that do not say it. The multi-agent system had no better passages and refused to answer: honest, but useless to the user. The single agent explained the difference and said that the defenses were not covered. But in its documents-only run, the same agent also gave defenses from memory, and its critic accepted them.
2. **Wrong route (multi-agent, w01).** "What is the ForcedLeak vulnerability in Salesforce Agentforce?" went to the documents agent, which found nothing in 3 searches. The supervisor stopped there and never tried the web.
3. **A true claim removed (single agent, w01).** It found the right pages, but its critic removed the sentence that explained the flaw, although a source states it. The answer says how ForcedLeak was fixed, not what it is.
4. **A half query (single agent, ds01).** Asked for the incidents filed under a risk, it queried the table of risks, not the table of incidents, and listed the risk itself as an "incident".

## Limits

- **15 questions, one run each.** Some categories have 1 or 2 questions. Small differences prove nothing, and another run could change them.
- **We wrote the questions** and the expected facts, knowing what the system can do.
- **The judge is an LLM**, and its prompt was corrected on the same 8 cases used to test it. It was right on 89% of its verdicts (342 of 384), but weak where it matters most: it accepted 24 statements that no source supports, 8 for each system.
- **The hand check was done by Claude, not by an independent person.** Claude also helped to build the system. Ten debatable verdicts are listed for the author to check. The relevance score was not checked.
- **Wrong citations are not measured.** A claim is compared with all the retrieved sources, not only with the one it cites.
- **SQL and web questions are not a fair test of "agentic".** Classic RAG loses there because it lacks the sources, not only because it is not agentic. Only the documents-only comparison isolates the agentic approach, and there it does not win.
- **Web answers change with time.** For each web question, the 3 systems ran on the same day.
