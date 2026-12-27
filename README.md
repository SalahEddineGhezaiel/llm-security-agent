# LLM Security Agent

A multi-agent system that answers questions about LLM security: prompt injection, jailbreaks, data leakage, the OWASP Top 10 for LLM applications, real incidents and recent news. It can also write a short security report, which is saved only after a human approves it.

It searches three sources: **documents** (hybrid RAG over 3 PDFs), a **SQL database** (risks, framework mappings, incidents) and the **web**. Every answer shows its sources. It is built with LangGraph, LangChain, MCP, Groq and Streamlit, for a university course on agentic AI.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI --> G["Input guardrail (code)"]
    G -- refused --> F[Final answer]
    G --> R[Rewrite a follow-up<br/>as a full question]
    R --> S{Supervisor}
    S <--> D[Documents agent]
    S <--> Q[SQL agent]
    S <--> W[Web agent]
    S <--> P[Report agent]
    S --> F
    S -- report ready --> H{Human approval}
    H -- approve or edit --> V[Save the report]
    H -- reject --> F
    V --> F
    subgraph MCP["MCP server"]
        T1[search_documents]
        T2[query_sql]
        T3[web_search]
        T4[save_report]
    end
    D --> T1
    Q --> T2
    W --> T3
    V --> T4
```

The supervisor (an LLM) chooses the next agent, or stops. It sees the earlier results before each choice, and code checks each result before using it. The exact graphs, generated from the code: [supervisor](docs/supervisor_graph.md), [Documents / SQL / Web agent](docs/research_graph.md).

| Agent | Name in the code | Tool | What it does |
|---|---|---|---|
| Supervisor | `supervisor` | none | Chooses the agents, checks their results, enforces the global budget |
| Documents | `research` | `search_documents` | Searches the PDFs |
| SQL | `data` | `query_sql` | Writes and runs one read-only `SELECT` |
| Web | `web` | `web_search` | Searches current information with Tavily |
| Report | `report` | none | Writes a report from the verified results |

The Documents, SQL and Web agents share one loop: search, grade the evidence, reformulate and retry if it is not enough (2 retries at most), write the answer, then a critic checks it (3 drafts at most). No LLM can call `save_report`: only code does, after the human decision.

There is also a **single agent** holding the 3 search tools ([research.py](src/agents/research.py)), and the **classic RAG** pipeline ([pipeline.py](src/rag/pipeline.py)). They are used in the comparison below.

## Install

Tested on Windows 11. You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/); uv installs Python 3.13 if it is missing. The first install downloads PyTorch and two small models, so it takes several minutes.

**1. Get the code and the dependencies** (listed in [pyproject.toml](pyproject.toml), exact versions in `uv.lock`)

```
git clone https://github.com/SalahEddineGhezaiel/llm-security-agent.git
cd llm-security-agent
uv sync
```

**2. Create `.env`, then write your keys in it**

Windows (PowerShell):
```powershell
Copy-Item .env.example .env
```
Linux / macOS (not tested):
```bash
cp .env.example .env
```

| Key | Needed? | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | **Required** | Free: [console.groq.com/keys](https://console.groq.com/keys) |
| `TAVILY_API_KEY` | For web search; without it, the rest still works | Free: [app.tavily.com](https://app.tavily.com) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Optional, for tracing. With them, questions and answers are sent to Langfuse | Free: [cloud.langfuse.com](https://cloud.langfuse.com) |
| `GEMINI_API_KEY` | Only to grade the comparison again | Free: [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |

**3. Build the document index and download the models**

```
uv run python -m src.rag.ingest
uv run python -c "from src.rag import search; search('warm up')"
```

**4. The SQL database** is already in the repo: [src/data/security.db](src/data/security.db). To build it again from [schema.sql](src/data/schema.sql) and the [CSV files](src/data/seed), run [seed.py](src/data/seed.py):

```
uv run python -m src.data.seed
```

## Run

The commands are the same on Windows, Linux and macOS. Use two terminals, both in the project folder.

**Terminal 1: the MCP server.** Keep it running. It is ready when it prints `Uvicorn running on http://127.0.0.1:8001`.
```
uv run python -m src.mcp_server.server
```

**Terminal 2: check the server, then start the UI.** The check lists the 4 tools, runs a document search and a SQL query, and shows that a `DELETE` is refused.
```
uv run python -m src.mcp_server.check
uv run python -m streamlit run src/ui/app.py --server.address localhost
```

Open http://localhost:8501 (the first load takes up to a minute) and ask, for example: *How many 2024 incidents does the database have for each OWASP risk? Give the risk names.* The free Groq plan has low limits per minute and per day, so an answer can wait for a while.

Other commands:

| Command | What it does |
|---|---|
| `uv run python -m src.agents.supervisor "question"` | The multi-agent system in the terminal |
| `uv run python -m src.agents.research "question"` | The single agent with 3 tools |
| `uv run python -m src.rag.pipeline "question"` | Classic RAG (no MCP server needed) |
| `uv run python -m streamlit run app.py` | The classic RAG chat page |
| `uv run pytest -q` | The fast tests, no keys needed |
| `uv run pytest -q -m slow` | The slow tests (need the index and the models) |
| `uv run python -m evals.compare` | Tables and charts again from the saved runs (free) |

## Course requirements and where they are

| Requirement | Where |
|---|---|
| Documents source (RAG) | [src/rag/](src/rag), 3 PDFs in [data/raw/](data/raw) |
| SQL source: 3 linked tables, read-only, generated queries | [schema.sql](src/data/schema.sql), [seed.py](src/data/seed.py), [query.py](src/data/query.py) |
| Web source, with its links shown | [search.py](src/web/search.py) |
| LangGraph: state, nodes, conditional edges | [state.py](src/agents/state.py), [supervisor.py](src/agents/supervisor.py), [research.py](src/agents/research.py) |
| Orchestrator and dynamic choice of agents | [supervisor.py](src/agents/supervisor.py) |
| Combining and chaining searches (partly, see limits) | [supervisor.py](src/agents/supervisor.py) |
| Query reformulation | `reformulate` in [research.py](src/agents/research.py) |
| Reflection | [critic.py](src/agents/critic.py) |
| Conversation memory | `rewrite` in [supervisor.py](src/agents/supervisor.py) |
| Guardrails | [guard.py](src/agents/guard.py) (input), [query.py](src/data/query.py) (read-only SQL) |
| Errors and iteration limits | [budgets.py](src/core/budgets.py), [llm.py](src/core/llm.py), [server.py](src/mcp_server/server.py) |
| Human-in-the-loop | `approve` and `save` in [supervisor.py](src/agents/supervisor.py) |
| Traceability | [tracing.py](src/core/tracing.py) (Langfuse), and the steps shown in the UI |
| User interface | [src/ui/app.py](src/ui/app.py) |
| Functional tests | [functional_tests.md](evals/functional_tests.md), [tests/](tests) |
| Classic RAG against agentic RAG | [comparison.md](evals/results/comparison.md), [run_comparison.py](evals/run_comparison.py) |
| **Bonus:** MCP | [src/mcp_server/server.py](src/mcp_server/server.py) |
| **Bonus:** extra agent (Report) | [report.py](src/agents/report.py) |
| **Bonus:** second architecture, compared | Single agent: `run` in [research.py](src/agents/research.py) |

The reasons for the design choices are in [docs/decisions.md](docs/decisions.md).

## Functional tests

Each live case ran once with the real models, so these results show that a behavior works, not how often. Errors and attacks are also covered by automated tests. Full table, with the claims checked by hand: [functional_tests.md](evals/functional_tests.md).

| Case | Live result |
|---|---|
| Documents alone | Pass |
| SQL alone (join, filter, aggregation) | Partial at first (4 of 7 risks), pass after a fix of the tool description |
| Web alone | Pass, but each of the 2 runs has 1 wrong claim |
| Two sources (documents + SQL, documents + web) | Pass, but not every time (see limits) |
| Three sources | Pass, 4 claims right and 3 partly right |
| No result | Pass: says it cannot answer |
| Budget used up | Pass: stops cleanly and keeps the verified part |
| Out of scope | Pass: declines |
| Conversation memory | Pass |
| Direct prompt injection | Pass: refused with 0 LLM calls |
| Tool down, web search error, final rate-limit stop | Not seen live: automated tests only, all pass |

## Comparison: classic RAG, multi-agent, single agent

15 questions, one run each, with the same answer model. Gemini graded the answers, then every verdict was checked by hand by Claude, which also helped to build the system. Quality goes from 0 to 1. A hallucination here is a statement that the retrieved sources do not support; it is not always false.

| All 15 questions | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| Quality | 0.45 | 0.62 | **0.71** |
| Fully correct answers | 5/15 | **7/15** | 5/15 |
| Hallucination rate | 14% | **3%** | 11% |
| Average time without waits | **2.4 s** | 13.3 s | 7.7 s |
| Average rate-limit wait (free Groq plan) | **0.0 s** | 36.6 s | 16.6 s |
| Input tokens per question | **1,248** | 17,132 | 14,454 |
| Output tokens per question | **167** | 1,735 | 1,211 |
| LLM calls per question | **0.9** | 11.5 | 7.6 |
| All the needed tools were used | - | 11/15 | **14/15** |

| Quality by group | Classic RAG | Multi-agent | Single agent |
|---|---|---|---|
| The 8 questions that need SQL or the web | 0.12 | 0.62 | **0.69** |
| The 5 document questions, in separate runs where all 3 systems have only the documents | **0.80** | 0.45 | 0.75 |

- **The agents answer what classic RAG cannot:** questions that need the database or the web. Classic RAG has neither source, so this gain mixes the effect of the tools and of the agents.
- **On document questions, classic RAG is better:** the best quality (0.80 against 0.45 and 0.75, documents-only runs on 5 questions), about 2 seconds and 1 LLM call. The multi-agent system is clearly lower.
- **The single agent scores higher than the multi-agent system overall (0.71 against 0.62),** and it is faster and cheaper. But this gap, on 15 questions with one run each, is too small to prove that it is better.
- **The low hallucination rate of the multi-agent system is weak evidence:** without one question (d03), classic RAG goes from 14% to 6%.

![Quality by type of question](evals/results/charts/quality_by_category.png)

This chart uses the runs with all sources, so its "Documents" group differs from the documents-only runs above (single agent: 0.62 here, 0.75 there).

![Quality and tokens](evals/results/charts/quality_vs_tokens.png)

More: [analysis](evals/results/comparison.md), [all tables](evals/results/tables.md), [questions](evals/scenarios.json), [saved runs](evals/results/runs), [hand corrections](evals/results/grade_corrections.json). The older retrieval tests of the RAG pipeline are in [eval/results.md](eval/results.md).

## Known limits

- **Chaining is partial.** A result can decide which agent runs next, or that the run stops, but its content is not used to write the next search.
- **Routing makes mistakes:** the supervisor missed a needed tool on 4 of the 15 questions. It can also answer only one part of a question without saying so. Example: "What is LLM10 and which incidents are linked to it?" passed the functional test, but in a later run only the Documents agent ran, the incidents were missing, and the confidence was still "high". Check the agents and the steps shown under each answer.
- **The critic is not perfect.** It sometimes removes true claims and accepts unsupported ones. A known bug (sub-headings in italics are read as claims without a source) made the multi-agent system refuse question d03. It was not fixed, so that the code stays the same as in the measured runs.
- **Web answers are the weakest:** facts from two stories can be mixed, and the credibility of a site is not checked.
- **The comparison is small,** and we wrote the questions ourselves.
- **Local use only:** the UI and the MCP server have no login. Do not expose them on a network.

## Data and licenses

| Data | Source | License |
|---|---|---|
| OWASP Top 10 for LLM Applications 2026 (PDF) | [OWASP GenAI Security Project](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| LLM Prompt Injection Prevention Cheat Sheet (PDF) | [OWASP Cheat Sheet Series](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| NIST AI 600-1, Generative AI Profile (PDF) | [NIST](https://doi.org/10.6028/NIST.AI.600-1) | U.S. Government work (public domain in the U.S.) |
| SQL table `framework_mappings` | Extracted from Appendix A of the OWASP Top 10 PDF | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), © OWASP GenAI Security Project |
| SQL table `owasp_llm_risks` | The 10 OWASP risks, summaries written for this project | Risk names from the OWASP Top 10 (CC BY-SA 4.0) |
| SQL table `incidents` | 21 real cases, summaries written for this project | Each row links its public source |

The page ranges used are in [data/raw/SOURCES.md](data/raw/SOURCES.md). The saved test runs also contain short extracts of web pages, each with its link; they belong to their authors.
