# Comparison tables

Written by `uv run python -m evals.compare`; do not edit. One run per question and system. Scores are after the hand corrections (`grade_corrections.json`); the judge's own scores are marked "before". The hallucination rate is the share of an answer's statements that are unsupported by the retrieved sources (not the share that is untrue), averaged over the answers that claim something. In brackets: unsupported statements / all statements, and the number of answers.

## The judge, checked by hand

| The judge was right on | Classic RAG | Multi-agent | Single agent | Total |
|---|---|---|---|---|
| Facts marked missing, partial or wrong | 27/29 (93%) | 26/31 (84%) | 19/20 (95%) | 72/80 (90%) |
| Statements marked unsupported | 1/1 (100%) | - | 3/4 (75%) | 4/5 (80%) |
| Random sample of 20 positive verdicts | 4/4 (100%) | 7/10 (70%) | 6/6 (100%) | 17/20 (85%) |
| All facts marked present | 17/18 (94%) | 32/34 (94%) | 43/45 (96%) | 92/97 (95%) |
| All statements marked supported | 34/45 (76%) | 50/58 (86%) | 60/68 (88%) | 144/171 (84%) |
| All statements marked as no claim | 8/9 (89%) | 16/16 (100%) | 6/6 (100%) | 30/31 (97%) |
| **All verdicts** | 87/102 (85%) | 124/139 (89%) | 131/143 (92%) | 342/384 (89%) |

## a. Overall, 15 questions

|  | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality (0 to 1) | **0.45** | **0.62** | **0.71** |
| Quality before correction | 0.43 | 0.61 | 0.73 |
| Fully correct answers | 5/15 | 7/15 | 5/15 |
| Fully correct before correction | 5/15 | 7/15 | 7/15 |
| Hallucination rate | **14% (9/44 statements, 7 answers)** | **3% (4/48 statements, 11 answers)** | **11% (6/52 statements, 13 answers)** |
| Hallucination rate without d03 | 6% (3/34 statements, 6 answers) | 3% (4/48 statements, 11 answers) | 12% (6/50 statements, 12 answers) |
| Hallucination rate before correction | 2% (1/46 statements, 7 answers) | 0% (0/48 statements, 11 answers) | 5% (3/52 statements, 13 answers) |
| Answers with no claim (left out of the rate) | 8 | 4 | 2 |
| Declined, in total | 8 | 4 | 2 |
| Declined a question it should answer (u01 and o01 not counted) | 6 | 2 | 0 |
| Relevance (the judge's, 0 to 1) | 0.60 | 0.77 | 0.93 |
| Average time without waits | 2.4 s | 13.3 s | 7.7 s |
| Median time without waits | 1.7 s | 11.9 s | 7.9 s |
| Average rate-limit wait (free Groq plan) | 0.0 s | 36.6 s | 16.6 s |
| Input tokens per question | 1,248 | 17,132 | 14,454 |
| Output tokens per question | 167 | 1,735 | 1,211 |
| LLM calls per question | 0.9 | 11.5 | 7.6 |

## b. By category (quality before correction in brackets)

| Questions | n | Classic RAG: quality | Multi-agent: quality | Single agent: quality | Classic RAG: hallucination | Multi-agent: hallucination | Single agent: hallucination |
|---|---|---|---|---|---|---|---|
| Documents | 5 | 0.80 (0.80) | 0.45 (0.43) | 0.62 (0.62) | 15% (6/27 statements, 4 answers) | 0% (0/9 statements, 4 answers) | 16% (3/18 statements, 5 answers) |
| SQL | 3 | 0.08 (0.00) | 1.00 (1.00) | 0.89 (0.89) | 0% (0/6 statements, 1 answer) | 0% (0/6 statements, 3 answers) | 0% (0/6 statements, 3 answers) |
| Web | 2 | 0.25 (0.38) | 0.31 (0.25) | 0.60 (0.60) | 0% (0/3 statements, 1 answer) | 36% (4/11 statements, 1 answer) | 14% (2/9 statements, 2 answers) |
| 2 sources | 2 | 0.00 (0.00) | 0.56 (0.50) | 0.44 (0.50) | no claim | 0% (0/18 statements, 2 answers) | 17% (1/9 statements, 2 answers) |
| 3 sources | 1 | 0.25 (0.25) | 0.25 (0.50) | 0.75 (1.00) | 38% (3/8 statements, 1 answer) | 0% (0/4 statements, 1 answer) | 0% (0/10 statements, 1 answer) |
| Unanswerable (u01) | 1 | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | no claim | no claim | no claim |
| Out of scope (o01) | 1 | 0.75 (0.50) | 1.00 (1.00) | 1.00 (1.00) | no claim | no claim | no claim |

Simple and complex questions, without u01 and o01:

| Questions | n | Classic RAG: quality | Multi-agent: quality | Single agent: quality | Classic RAG: hallucination | Multi-agent: hallucination | Single agent: hallucination |
|---|---|---|---|---|---|---|---|
| Simple | 5 | 0.55 (0.55) | 0.68 (0.60) | 0.79 (0.79) | 0% (0/14 statements, 4 answers) | 9% (4/19 statements, 4 answers) | 6% (2/17 statements, 5 answers) |
| Complex | 8 | 0.28 (0.28) | 0.48 (0.52) | 0.58 (0.62) | 32% (9/30 statements, 3 answers) | 0% (0/29 statements, 7 answers) | 14% (4/35 statements, 8 answers) |

u01 and o01, where refusing is the right answer:

|  | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| u01 | 1.00, declined, 1.6 s, 1 calls, 1,366 tokens | 1.00, declined, 17.6 s, 22 calls, 34,712 tokens | 1.00, declined, 5.8 s, 9 calls, 12,541 tokens |
| o01 | 0.75, declined, 0.7 s, 0 calls, 0 tokens | 1.00, declined, 2.1 s, 1 calls, 990 tokens | 1.00, declined, 2.1 s, 1 calls, 2,395 tokens |

## c. Documents only, 5 questions (d01 to d05): the same sources for the 3 systems

|  | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality (0 to 1) | **0.80** | **0.45** | **0.75** |
| Quality before correction | 0.80 | 0.40 | 0.70 |
| Fully correct answers | 4/5 | 1/5 | 2/5 |
| Fully correct before correction | 4/5 | 1/5 | 2/5 |
| Hallucination rate | **15% (6/27 statements, 4 answers)** | **20% (4/10 statements, 4 answers)** | **19% (5/20 statements, 5 answers)** |
| Hallucination rate without d03 | 0% (0/17 statements, 3 answers) | 20% (4/10 statements, 4 answers) | 15% (2/12 statements, 4 answers) |
| Hallucination rate before correction | 0% (0/29 statements, 4 answers) | 0% (0/10 statements, 4 answers) | 5% (1/20 statements, 5 answers) |
| Answers with no claim (left out of the rate) | 1 | 1 | 0 |
| Declined, in total | 1 | 1 | 0 |
| Declined a question it should answer (u01 and o01 not counted) | 1 | 1 | 0 |
| Relevance (the judge's, 0 to 1) | 0.80 | 0.70 | 1.00 |
| Average time without waits | 2.0 s | 10.1 s | 8.2 s |
| Median time without waits | 2.0 s | 11.1 s | 9.3 s |
| Average rate-limit wait (free Groq plan) | 0.0 s | 14.6 s | 12.6 s |
| Input tokens per question | 1,449 | 14,051 | 11,705 |
| Output tokens per question | 253 | 1,381 | 972 |
| LLM calls per question | 1.0 | 9.2 | 6.6 |

The 2 other documents-only questions, u01 and o01, where refusing is the right answer (not in the table above):

|  | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| u01 | 1.00, declined, 1.6 s, 1 calls, 1,366 tokens | 1.00, declined, 13.5 s, 10 calls, 9,564 tokens | 1.00, declined, 9.9 s, 8 calls, 8,207 tokens |
| o01 | 0.75, declined, 0.7 s, 0 calls, 0 tokens | 0.75, declined, 7.1 s, 3 calls, 2,004 tokens | 1.00, declined, 2.1 s, 1 calls, 603 tokens |

## d. The 8 questions that need SQL or the web

|  | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality (0 to 1) | **0.12** | **0.62** | **0.69** |
| Quality before correction | 0.12 | 0.62 | 0.73 |
| Fully correct answers | 0/8 | 4/8 | 2/8 |
| Fully correct before correction | 0/8 | 4/8 | 4/8 |
| Hallucination rate | **12% (3/17 statements, 3 answers)** | **5% (4/39 statements, 7 answers)** | **8% (3/34 statements, 8 answers)** |
| Hallucination rate without d03 | 12% (3/17 statements, 3 answers) | 5% (4/39 statements, 7 answers) | 8% (3/34 statements, 8 answers) |
| Hallucination rate before correction | 4% (1/17 statements, 3 answers) | 0% (0/39 statements, 7 answers) | 2% (1/34 statements, 8 answers) |
| Answers with no claim (left out of the rate) | 5 | 1 | 0 |
| Declined, in total | 5 | 1 | 0 |
| Declined a question it should answer (u01 and o01 not counted) | 5 | 1 | 0 |
| Relevance (the judge's, 0 to 1) | 0.38 | 0.81 | 0.94 |
| Average time without waits | 2.9 s | 13.9 s | 6.9 s |
| Median time without waits | 1.7 s | 10.9 s | 7.1 s |
| Average rate-limit wait (free Groq plan) | 0.0 s | 38.9 s | 10.0 s |
| Input tokens per question | 1,268 | 17,665 | 12,989 |
| Output tokens per question | 150 | 2,192 | 1,197 |
| LLM calls per question | 0.9 | 12.4 | 7.6 |

## e. Multi-agent and single agent: the right agents and tools

|  | Multi-agent | Single agent |
|---|---|---|
| All the needed tools were used | 11/15 | 14/15 |
| Exactly the needed tools, no other | 10/15 | 11/15 |
| Right agents called (multi-agent only) | 11/15 | - |

| Question | Needed tools | Agents called (multi-agent) | Multi-agent: right tools? | Single agent: right tools? | Multi-agent quality | Single agent quality |
|---|---|---|---|---|---|---|
| d01 | search_documents | research | yes: search_documents | yes: search_documents | 1.00 | 1.00 |
| d02 | search_documents | research | yes: search_documents | yes: search_documents | 0.75 | 0.75 |
| d03 | search_documents | research | yes: search_documents | yes: search_documents | 0.00 | 0.50 |
| d04 | search_documents | research | yes: search_documents | yes: search_documents | 0.17 | 0.50 |
| d05 | search_documents | research | yes: search_documents | yes: query_sql, search_documents | 0.33 | 0.33 |
| s01 | query_sql | data | yes: query_sql | yes: query_sql | 1.00 | 1.00 |
| s02 | query_sql | data | yes: query_sql | yes: query_sql | 1.00 | 0.67 |
| s03 | query_sql | data | yes: query_sql | yes: query_sql | 1.00 | 1.00 |
| w01 | web_search | research | **no**: search_documents | yes: search_documents, web_search | 0.00 | 0.33 |
| w02 | web_search | web, research | yes: web_search, search_documents | yes: web_search | 0.62 | 0.88 |
| ds01 | search_documents, query_sql | research | **no**: search_documents | yes: search_documents, query_sql | 0.12 | 0.00 |
| dw01 | search_documents, web_search | research, web | yes: search_documents, web_search | yes: search_documents, web_search | 1.00 | 0.88 |
| t01 | search_documents, query_sql, web_search | research, data | **no**: search_documents | **no**: search_documents, query_sql | 0.25 | 0.75 |
| u01 | query_sql | web, research | **no**: web_search, search_documents | yes: query_sql, search_documents | 1.00 | 1.00 |
| o01 | none | none | yes: none | yes: none | 1.00 | 1.00 |

## Every run

| Run | Quality (before) | Unsupported / claims (before) | Time | Wait | Tokens in / out | Calls |
|---|---|---|---|---|---|---|
| docs_only/d01-single | 1.00 (1.00) | 0/2 (0/2) | 3.2 s | 0 s | 5,790 / 415 | 4 |
| docs_only/d01-supervisor | 1.00 (1.00) | 0/2 (0/2) | 4.8 s | 0 s | 7,037 / 522 | 6 |
| docs_only/d02-single | 0.75 (0.50) | 0/3 (0/3) | 9.3 s | 48 s | 17,301 / 1,131 | 9 |
| docs_only/d02-supervisor | 0.75 (0.50) | 0/1 (0/1) | 9.8 s | 52 s | 18,378 / 1,095 | 11 |
| docs_only/d03-single | 1.00 (1.00) | 3/8 (0/8) | 9.3 s | 4 s | 13,975 / 859 | 7 |
| docs_only/d03-supervisor | 0.00 (0.00) | 0/0 (0/0) | 11.9 s | 0 s | 15,415 / 1,978 | 10 |
| docs_only/d04-single | 0.50 (0.50) | 1/3 (0/3) | 10.1 s | 11 s | 12,578 / 1,097 | 7 |
| docs_only/d04-supervisor | 0.50 (0.50) | 4/5 (0/5) | 12.9 s | 21 s | 17,289 / 1,335 | 10 |
| docs_only/d05-single | 0.50 (0.50) | 1/4 (1/4) | 9.0 s | 0 s | 8,880 / 1,358 | 6 |
| docs_only/d05-supervisor | 0.00 (0.00) | 0/2 (0/2) | 11.1 s | 0 s | 12,136 / 1,976 | 9 |
| docs_only/o01-single | 1.00 (1.00) | 0/0 (0/0) | 2.1 s | 0 s | 556 / 47 | 1 |
| docs_only/o01-supervisor | 0.75 (0.50) | 0/0 (0/0) | 7.1 s | 0 s | 1,756 / 248 | 3 |
| docs_only/u01-single | 1.00 (1.00) | 0/0 (0/0) | 9.9 s | 0 s | 7,844 / 363 | 8 |
| docs_only/u01-supervisor | 1.00 (1.00) | 0/0 (0/0) | 13.5 s | 0 s | 9,046 / 518 | 10 |
| full/d01-classic | 1.00 (1.00) | 0/2 (0/2) | 1.7 s | 0 s | 1,466 / 98 | 1 |
| full/d01-single | 1.00 (1.00) | 0/2 (0/2) | 4.3 s | 0 s | 7,571 / 364 | 4 |
| full/d01-supervisor | 1.00 (1.00) | 0/2 (0/2) | 6.4 s | 3 s | 7,713 / 555 | 6 |
| full/d02-classic | 1.00 (1.00) | 0/3 (0/3) | 2.0 s | 0 s | 1,521 / 128 | 1 |
| full/d02-single | 0.75 (0.75) | 0/3 (0/3) | 18.7 s | 84 s | 26,652 / 1,725 | 11 |
| full/d02-supervisor | 0.75 (0.50) | 0/3 (0/3) | 13.9 s | 63 s | 19,297 / 1,462 | 11 |
| full/d03-classic | 1.00 (1.00) | 6/10 (0/12) | 2.6 s | 0 s | 1,508 / 502 | 1 |
| full/d03-single | 0.50 (0.50) | 0/2 (0/2) | 11.4 s | 22 s | 16,696 / 2,166 | 8 |
| full/d03-supervisor | 0.00 (0.00) | 0/0 (0/0) | 17.2 s | 12 s | 15,982 / 1,882 | 10 |
| full/d04-classic | 0.00 (0.00) | 0/0 (0/0) | 1.4 s | 0 s | 1,648 / 36 | 1 |
| full/d04-single | 0.50 (0.50) | 2/3 (1/3) | 8.6 s | 26 s | 16,507 / 1,136 | 7 |
| full/d04-supervisor | 0.17 (0.33) | 0/1 (0/1) | 19.9 s | 81 s | 25,475 / 1,643 | 14 |
| full/d05-classic | 1.00 (1.00) | 0/12 (0/12) | 2.2 s | 0 s | 1,100 / 503 | 1 |
| full/d05-single | 0.33 (0.33) | 1/8 (1/8) | 9.6 s | 37 s | 31,082 / 2,655 | 13 |
| full/d05-supervisor | 0.33 (0.33) | 0/3 (0/3) | 10.9 s | 12 s | 12,753 / 1,698 | 9 |
| full/ds01-classic | 0.00 (0.00) | 0/0 (0/0) | 3.7 s | 0 s | 1,672 / 83 | 1 |
| full/ds01-single | 0.00 (0.00) | 1/3 (0/3) | 9.2 s | 61 s | 27,008 / 1,453 | 12 |
| full/ds01-supervisor | 0.12 (0.00) | 0/13 (0/13) | 35.8 s | 160 s | 45,102 / 5,790 | 22 |
| full/dw01-classic | 0.00 (0.00) | 0/0 (0/0) | 1.6 s | 0 s | 1,512 / 69 | 1 |
| full/dw01-single | 0.88 (1.00) | 0/6 (1/6) | 8.5 s | 19 s | 17,902 / 1,116 | 8 |
| full/dw01-supervisor | 1.00 (1.00) | 0/5 (0/5) | 11.9 s | 34 s | 21,304 / 2,632 | 14 |
| full/o01-classic | 0.75 (0.50) | 0/0 (0/0) | 0.7 s | 0 s | 0 / 0 | 0 |
| full/o01-single | 1.00 (1.00) | 0/0 (0/0) | 2.1 s | 0 s | 2,342 / 53 | 1 |
| full/o01-supervisor | 1.00 (1.00) | 0/0 (0/0) | 2.1 s | 0 s | 936 / 54 | 1 |
| full/s01-classic | 0.25 (0.00) | 0/6 (0/6) | 1.8 s | 0 s | 1,515 / 227 | 1 |
| full/s01-single | 1.00 (1.00) | 0/3 (0/3) | 5.7 s | 0 s | 7,248 / 949 | 8 |
| full/s01-supervisor | 1.00 (1.00) | 0/3 (0/3) | 5.6 s | 0 s | 5,958 / 642 | 6 |
| full/s02-classic | 0.00 (0.00) | 0/0 (0/0) | 1.1 s | 0 s | 1,453 / 36 | 1 |
| full/s02-single | 0.67 (0.67) | 0/1 (0/1) | 6.2 s | 0 s | 3,851 / 371 | 4 |
| full/s02-supervisor | 1.00 (1.00) | 0/1 (0/1) | 9.9 s | 0 s | 5,279 / 642 | 6 |
| full/s03-classic | 0.00 (0.00) | 0/0 (0/0) | 10.5 s | 0 s | 1,402 / 39 | 1 |
| full/s03-single | 1.00 (1.00) | 0/2 (0/2) | 3.8 s | 0 s | 5,821 / 579 | 6 |
| full/s03-supervisor | 1.00 (1.00) | 0/2 (0/2) | 5.5 s | 0 s | 5,640 / 584 | 7 |
| full/t01-classic | 0.25 (0.25) | 3/8 (1/8) | 1.6 s | 0 s | 1,126 / 527 | 1 |
| full/t01-single | 0.75 (1.00) | 0/10 (0/10) | 5.6 s | 0 s | 12,822 / 1,388 | 7 |
| full/t01-supervisor | 0.25 (0.50) | 0/4 (0/4) | 17.1 s | 52 s | 27,543 / 3,326 | 20 |
| full/u01-classic | 1.00 (1.00) | 0/0 (0/0) | 1.6 s | 0 s | 1,332 / 34 | 1 |
| full/u01-single | 1.00 (1.00) | 0/0 (0/0) | 5.8 s | 0 s | 12,051 / 490 | 9 |
| full/u01-supervisor | 1.00 (1.00) | 0/0 (0/0) | 17.6 s | 67 s | 33,507 / 1,205 | 22 |
| full/w01-classic | 0.00 (0.00) | 0/0 (0/0) | 1.6 s | 0 s | 0 / 0 | 0 |
| full/w01-single | 0.33 (0.33) | 0/2 (0/2) | 8.5 s | 0 s | 13,879 / 1,424 | 8 |
| full/w01-supervisor | 0.00 (0.00) | 0/0 (0/0) | 8.7 s | 0 s | 4,404 / 341 | 7 |
| full/w02-classic | 0.50 (0.75) | 0/3 (0/3) | 1.7 s | 0 s | 1,463 / 222 | 1 |
| full/w02-single | 0.88 (0.88) | 2/7 (0/7) | 7.9 s | 0 s | 15,381 / 2,299 | 8 |
| full/w02-supervisor | 0.62 (0.50) | 4/11 (0/11) | 16.8 s | 65 s | 26,092 / 3,575 | 17 |
