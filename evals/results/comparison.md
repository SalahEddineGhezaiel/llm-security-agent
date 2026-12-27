# Classic RAG, multi-agent and single agent: analysis

15 questions, one run each, on 3 systems: **classic RAG** (documents only), the **multi-agent** system (a supervisor with Documents, SQL and Web agents) and a **single agent** holding the same 3 tools. All use the same answer model and settings. Gemini graded the answers; then every verdict was checked by hand. All numbers are in [tables.md](tables.md), every correction in [grade_corrections.json](grade_corrections.json).

| 15 questions | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality, 0 to 1 (before correction) | 0.45 (0.43) | 0.62 (0.61) | **0.71** (0.73) |
| Fully correct answers | 5 | **7** | 5 |
| Hallucination rate | 14% (9 of 44 statements, 7 answers) | **3%** (4 of 48, 11 answers) | 11% (6 of 52, 13 answers) |
| Hallucination rate before correction | 2% (1 of 46, 7 answers) | 0% (0 of 48, 11 answers) | 5% (3 of 52, 13 answers) |
| Hallucination rate without d03 | 6% (3 of 34, 6 answers) | 3% (4 of 48, 11 answers) | 12% (6 of 50, 12 answers) |
| Declined a question it should answer (u01 and o01 not counted) | 6 | 2 | **0** |
| Average time, waits not counted | **2.4 s** | 13.3 s | 7.7 s |
| Input / output tokens per question | **1,248 / 167** | 17,132 / 1,735 | 14,454 / 1,211 |
| LLM calls per question | **0.9** | 11.5 | 7.6 |

**Hallucination** here means *unsupported by the retrieved sources*. It does not mean untrue: some of these statements are correct, but nothing the system had read says so. The rate is the average of the rates per answer, over the answers that claim something. It is not the total of unsupported statements divided by the total of statements: that is why 9 of 44 gives 14% and not 20%.

![Quality by type of question](charts/quality_by_category.png)

## What the agents improve

**They answer questions classic RAG can't.** On the 8 questions that need SQL or the web, quality goes from 0.12 (classic RAG) to 0.62 (multi-agent) and 0.69 (single agent). SQL is the clearest gain: 1.00 and 0.89, against 0.08. The web gain is small for the multi-agent system: 0.31 against 0.25, on 2 questions only (0.00 on w01, 0.62 on w02). The single agent gets 0.60.

**We did not test where this gain comes from.** Classic RAG has neither the database nor the web, so the agents differ from it in two ways at once: more tools, and an agentic design. Separating them would need a non-agentic system with the same 3 tools.

**The multi-agent system has the fewest unsupported statements,** but the evidence is weak. Classic RAG's 14% depends on one answer: without d03 it is 6%, against 3%. All 4 unsupported statements of the multi-agent system are in one answer too (w02), and they depend on how one source sentence is read (see Limits). Its critic is not a full explanation, because the single agent has the same critic and 11%.

## What they do not improve

**With the same sources, the agents did not do better.** On the 5 document questions (d01 to d05), with every system limited to the documents:

| Documents only, 5 questions | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality | **0.80** | 0.45 | 0.75 |
| Fully correct answers | **4** | 1 | 2 |
| Hallucination rate | 15% (6 of 27 statements, 4 answers) | 20% (4 of 10, 4 answers) | 19% (5 of 20, 5 answers) |
| Hallucination rate without d03 | 0% (0 of 17, 3 answers) | 20% (4 of 10, 4 answers) | 15% (2 of 12, 4 answers) |
| Average time, waits not counted | **2.0 s** | 10.1 s | 8.2 s |
| Input / output tokens per question | **1,449 / 253** | 14,051 / 1,381 | 11,705 / 972 |
| LLM calls per question | **1.0** | 9.2 | 6.6 |

Classic RAG and the single agent are close (0.80 and 0.75); the multi-agent system is clearly lower. The 2 other documents-only questions, u01 (no answer exists) and o01 (out of scope), are kept apart because refusing is right there. The 3 systems declined both: u01 scores 1.00 for all; o01 scores 0.75, 0.75 and 1.00.

**Why the multi-agent system scores low on documents.** Causes read in the saved runs and their traces:

| Question | Full | Documents only | Cause |
|---|---|---|---|
| d01 | 1.00 | 1.00 | None: it found the right passage and the first draft was accepted. |
| d02 | 0.75 | 0.75 | Both runs: the answer leaves out the reason (a guardrail is an LLM too), although the passage it cites says it. |
| d03 | 0.00 | 0.00 | Both runs: a formatting rule rejected all 3 drafts, because sub-headings in italics ("*Training-data poisoning*") had no citation. The system then refused to answer. |
| d04 | 0.17 | 0.50 | Both runs: the searches missed NIST's "confabulation" passage and OWASP's pages 43-44. Full: 3 searches, and only OWASP's part is answered. Documents only: it filled the gap with OWASP's advice for other risks, which matches expected items but is unsupported. |
| d05 | 0.33 | 0.00 | Both runs: the search, with the title of another document added to it, missed page 26, and the system judged its passages sufficient, so it did not search again. Documents only: the critic also removed a supported claim on human approval. |

None of these causes is a measurement error: they are real behaviors of the system. d03 is a bug in the agents' code. It was not fixed, because the comparison measures the system as it was. What d03 would score without it is unknown: the drafts explain the difference well, but no passage from OWASP's prevention pages was retrieved, so the critic could still have removed some defenses. Even with a full score on d03, the multi-agent system would reach at most 0.65 on these 5 questions, still below classic RAG's 0.80.

**The critic also removes good content.** Besides d03 and d05, it removed a true claim from the single agent's answer on w01.

## What it costs

Averages over all 15 questions, compared with classic RAG: about 13 times more tokens and 5.6 times more time for the multi-agent system, 11 times more tokens and 3.2 times more time for the single agent. These averages include SQL and web questions, which classic RAG often declines cheaply. On the 5 document questions, with the same sources, the ratios are lower: 9.1 times more tokens and 5.2 times more time (multi-agent), 7.4 and 4.2 times (single agent).

On the free Groq plan, the rate limits add a wait of 37 s (multi-agent) and 17 s (single agent) per question, over the 15 questions. The unanswerable question shows the waste: the 3 systems give the same correct refusal, after 1 call for classic RAG, 9 for the single agent and 22 for the multi-agent system.

![Quality and cost](charts/quality_vs_tokens.png)

## When classic RAG is enough

When the answer is in the documents: in this test, quality at least as good, 1 LLM call, about 2 seconds. Agents are worth their cost when a question needs live data, a database, or several sources. A cheap improvement would be to try classic RAG first and call the agents only when it declines. We did not test it.

## Multi-agent or single agent?

In this test, **the single agent is the better choice overall**: higher quality (0.71 against 0.62), less time, fewer tokens. The main reason is routing. It used all the needed tools on 14 questions out of 15, the supervisor on 11. The supervisor sent w01 (a web question) to the documents, never called the SQL agent on ds01, and did not finish t01.

The multi-agent system is better on some points: more fully correct answers (7 against 5), fewer unsupported statements, and SQL questions all correct. It also keeps each agent limited to one tool, which matters for security but is not measured here. With 15 questions, a difference of 0.09 does not prove that one architecture is better.

## Three sources: the functional test passed, but t01 scored 0.25

Both are true because they measure different things on different questions. The [functional test](../functional_tests.md) (case 5, one live run) checks the behavior: on its question, the 3 agents ran and each part of the answer had its source. The comparison grades the content of the answer, and on t01 the supervisor did not get that far.

On t01, only 2 of the 3 agents ran. The Documents agent ran twice: its first answer, to the whole question, was rejected by its critic; the second, on the risk part only, was accepted. The SQL agent ran once but answered without querying the database, so its answer was not used. The Web agent was never called: the supervisor stopped. Only 1 of the 4 expected facts is in the answer, hence 0.25. So the functional test shows that the system *can* combine three sources, not that it does so every time.

## Four real failures

1. **The right answer, without evidence (classic RAG, d03).** Asked how to defend against poisoning, it gave a good answer and got full marks. But the 4 passages it had read describe mainly the attacks: 6 statements are unsupported by the retrieved sources, although 5 of them are in passages that carry a citation. The multi-agent system refused to answer, not out of caution but because of the formatting rule described above. The single agent explained the difference and said that the defenses were not covered. But in its documents-only run, the same agent also gave 3 unsupported defenses, and its critic accepted them.
2. **Wrong route (multi-agent, w01).** "What is the ForcedLeak vulnerability in Salesforce Agentforce?" went to the documents agent, which found nothing in 3 searches. The supervisor stopped there and never tried the web.
3. **A true claim removed (single agent, w01).** It found the right pages, but its critic removed the sentence that explained the flaw, although a source states it. The answer says how ForcedLeak was fixed, not what it is.
4. **A half query (single agent, ds01).** Asked for the incidents filed under a risk, it queried the table of risks, not the table of incidents, and listed the risk itself as an "incident".

## Limits

- **A known bug is part of the results:** the critic's formatting rule that rejected d03. It was not fixed, because the agents must stay the same as in the measured runs.
- **One source is slightly ambiguous (w02).** It says that researchers scanned 1,808 MCP servers, then "43% involved shell or command injection". We read 43% as a share of the vulnerabilities found; the answers say it is a share of the servers. If the answers' reading is right, the multi-agent system has 0 unsupported statements over the 15 questions, and the single agent has 4 instead of 6.
- **15 questions, one run each.** Some categories have 1 or 2 questions. Small differences prove nothing, and another run could change them.
- **We wrote the questions** and the expected facts, knowing what the system can do.
- **The judge is an LLM**, and its prompt was corrected on the same 8 cases used to test it. It was right on 89% of its verdicts (342 of 384), but weak where it matters most: it accepted 24 statements that are unsupported by the retrieved sources, 8 for each system.
- **The hand check was done by Claude, not by an independent person, and it was not blind:** Claude knew which system had written each answer, and it also helped to build the system. This can bias the corrections. The author then confirmed the d03 (classic RAG) and w02 verdicts; the rest of the hand review was done by Claude alone. The debatable verdicts are marked in [grade_corrections.json](grade_corrections.json). The relevance score was not checked.
- **Wrong citations are not measured.** A claim is compared with all the retrieved sources, not only with the one it cites.
- **SQL and web questions are not a fair test of "agentic".** Classic RAG lacks those sources, so the result mixes the effect of the tools and of the agentic design. Only the documents-only comparison gives the 3 systems the same sources; there the agents do not win, on 5 questions.
- **Web answers change with time.** For each web question, the 3 systems ran on the same day.
