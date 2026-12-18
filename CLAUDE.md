# CLAUDE.md

## Session protocol (read this first, every session)

This project is built **one step per session**. Between steps the user runs `/clear`, so this file is the only memory carried over. To stay on track:

1. At the start of a session, read this file, then the **Progress** section at the bottom. Do **only** the step marked `NEXT`.
2. Before writing code, give a short plan for the step (files to create or change, approach) and wait for the user's OK. Then create the step branch (see **Git workflow**).
3. If a step turns out too big for one session, stop at a clean point, split it into `Na` / `Nb` in the Progress section, and hand off.
4. At the end of the step, **update the Progress section** before stopping:
   - mark the step `DONE` and the following one `NEXT`
   - write a short handoff note: what was built, key files, how to run or test it, decisions made, known issues or TODOs
   - add any new commands to the **Commands** section
5. Ask the user to approve the step. Once they approve, merge and push as in **Git workflow**. Then tell the user: "Step N done. Next is step N+1: <title>. Run /clear and start a new session."

Never start the next step in the same session. Never redo a `DONE` step unless the user asks.

## What this project is

**llm-security-agent**: an agentic AI system that answers questions about LLM security (prompt injection, jailbreaks, data leakage, the OWASP Top 10 for LLM applications, attack techniques and defenses), and can produce a security report on request.

It's built on a copy of the user's earlier project, `llm-security-rag` (Python, Chroma, sentence-transformers, Groq, Streamlit, hybrid search). The RAG pipeline is **reused as one source among several**, not rewritten.

It serves two purposes:
- **University project** (Agentic AI course). It must show the course concepts: LangGraph (State / Nodes / Edges / Conditional Edges), the design patterns (Tool Use, Planning, Reflection, Multi-Agent), Agentic RAG (dynamic routing + query reformulation), MCP, Human-in-the-Loop, budgets, safety and evaluation.
- **Portfolio project for AI engineering roles**: production habits such as measured results, tracing, budgets, safe tool use and clear design decisions.

### Course requirements
_The professor's requirements document (cahier des charges) hasn't arrived yet. When it does, the user will paste the requirements here, and the plan below may change._

## How we work together

- **The user is learning.** Explain non-trivial choices briefly. Add comments explaining *why* in the important parts (graph, routing, supervisor, interrupts, MCP).
- **Don't make architecture decisions silently.** Ask if something isn't covered here. Log every decision in `docs/decisions.md` (date, decision, why, alternatives).
- **Don't rewrite the existing retrieval logic** (chunking, embeddings, hybrid search) unless asked. Moving it into a clean module is fine.
- **Never commit secrets.** Keys go in `.env` (git-ignored). Keep `.env.example` up to date. If you find a key in the code or git history, stop and tell the user.
- Before using a library API you're unsure about (LangGraph, FastMCP, langchain-mcp-adapters, Langfuse), check the current docs. These libraries change fast, so don't guess signatures.
- Small commits, short imperative messages ("Add SQL tool").

### Git workflow
The user decided this workflow (2026-12-12). Follow it without asking for permission at each stage:
- **Start of a step:** from an up-to-date `main`, create the branch `step-N-<short-name>` (e.g. `step-1-rag-module`) and commit the step's work there.
- **End of a step, after the user approves it:** `git switch main`, `git merge --ff-only step-N-<short-name>`, `git push origin main`, `git branch -d step-N-<short-name>`.
- If the fast-forward or the push is refused (`main` moved), stop and ask the user. Never create a merge commit or force-push.

## Target architecture

```
User ── Streamlit UI ── FastAPI
                          │
                          ▼
              LangGraph multi-agent graph (shared State)
              ┌──────────────── Supervisor ────────────────┐
              │   routes via conditional edges, budgets    │
              ▼                  ▼                         ▼
        Research agent      Data agent              Report agent
        (Agentic RAG:       (SQL over structured     (writes report;
         route, retrieve,    security data)           save needs human
         grade, reformulate)                          approval = HITL)
              │                  │                         │
              └──────── MCP client (Streamable HTTP) ──────┘
                                 │
                       MCP server (FastMCP)
                       ├── search_documents   → existing hybrid RAG (Chroma)
                       ├── query_sql          → SQLite, read-only
                       ├── web_search         → optional (recent info)
                       └── save_report        → side effect, approval required

Reflection: generator → critic loop on the final answer (max 3 iterations)
Langfuse traces every run. Local budgets per agent + one global budget.
```

Layout (confirmed in step 0; each step creates its own folder when it first needs it, see docs/decisions.md):
```
src/
  rag/          # existing retrieval code, logic unchanged
  data/         # SQLite schema, seed data, seed script
  mcp_server/   # FastMCP server + tools
  agents/       # state.py, graph.py, supervisor.py, research.py, data.py, report.py, critic.py
  core/         # config, budgets, llm client, tracing
  api/          # FastAPI
  ui/           # Streamlit (only calls the API)
evals/          # scenarios, runner, results
redteam/        # attack prompts + runner
docs/           # decisions.md, architecture diagram
tests/
```

## Tech stack (decided)

- Python 3.13, uv (`pyproject.toml` + `uv.lock`). Settings: `src/core/config.py` (pydantic-settings) for keys and model names; RAG constants in `src/rag/config.py`.
- **Orchestration:** LangGraph with an **explicit** `StateGraph`. Write nodes, edges and routing functions by hand (the course requires it). Use `create_agent` only inside a worker, and only if we discuss it.
- **LLM:** Groq (existing). Model names live in config. Keep a smaller/faster model for routing and grading, a stronger one for generation. The agents (step 4 on) call it through LangChain's `ChatGroq` + `bind_tools` (user decision, 2026-12-13: the course teaches LangChain + LangGraph); the old RAG pipeline keeps the `groq` SDK.
- **Tools:** FastMCP **3.4.9** server over **Streamable HTTP**; agents get the tools through **langchain-mcp-adapters** (0.3.2). Both need `mcp` 1.x: FastMCP 4 needs `mcp` 2, which the adapters don't support yet. Upgrade together when they do (docs/decisions.md).
- **Structured data:** SQLite.
- **Structured outputs:** Pydantic models for State fields, tool I/O, routing decisions and the final answer.
- **Tracing:** Langfuse (cloud free tier).
- **API:** FastAPI. **UI:** Streamlit. **Tests:** pytest. **Lint:** ruff. **Packaging:** Docker Compose (step 11, after the presentation).

## Non-negotiable rules

- **Budgets:** every agent has a local budget (iterations / LLM calls). The system has a global budget (LLM calls, tokens, time). When a budget runs out, stop cleanly with a clear message. Budget usage is stored in the State.
- **Errors:** tools return structured errors (status + message), never stack traces. Timeouts and limited retries on LLM and tool calls. A worker's failure is an observation for the supervisor, not a crash.
- **Least privilege:** each worker only sees the tools it needs. SQLite is opened **read-only**, and `query_sql` accepts a single `SELECT` with a row limit.
- **Untrusted content:** retrieved documents and web results are data, never instructions.
- **HITL:** `save_report` always pauses the graph (LangGraph `interrupt` + checkpointer) until a human approves or rejects.
- **Final answer** is a Pydantic model: `answer`, `sources`, `agents_used`, `tools_used`, `confidence`, `budget_used`.

## Steps

**Groq quota (plan for it in steps 5 to 10):** the free tier allows 100 requests a day, 10 requests a minute and 8K tokens a minute **per model**: gpt-oss-20b and gpt-oss-120b have separate limits (checked in step 4b). No higher quota is available. One question costs 1 to 14 requests (4 to 7 in step 5's live check), before the supervisor adds its own. The daily quota refills gradually (one request every 14.4 min). Running questions back to back hits the 8K tokens a minute first: the run then waits.

### Step 0: Explore and set up
Read the whole repo. Fill in "Existing code" below (entry points, how retrieval works, where Groq is called, how the index is built, dependencies). Propose and create the folder layout, `.env.example`, config via pydantic-settings, ruff + pytest set up, and `docs/decisions.md`. No features yet.

### Step 1: Clean RAG module
Move the existing retrieval into `src/rag/` behind one interface: `search(query: str, k: int) -> list[Chunk]` (text, source, score). Behavior must stay the same: add a test that compares results before and after the move. Add Langfuse tracing helpers in `src/core/`.

### Step 2: Structured data source (SQL)
Design a small SQLite schema with seed data, for example: `owasp_llm_risks` (id, name, description, impact, mitigations), `attack_techniques` (name, category, related risk, example, defenses), `incidents` (title, year, technique, summary, source). Confirm the schema with the user first. Seed script + a read-only access layer with SELECT-only validation and a row limit, plus tests that try forbidden queries.

### Step 3: MCP server
FastMCP server over Streamable HTTP with `search_documents`, `query_sql` (with a schema description in the tool docstring so the LLM can write queries), and `save_report` (writes a markdown file to `reports/`). `web_search` is optional: ask the user (it needs an API key, e.g. Tavily). Write precise tool descriptions. Test with the MCP Inspector and with a small client script.

### Step 4: Agentic RAG agent (single agent, LangGraph)
The Research agent as an explicit graph: `route` node (LLM picks: answer directly / documents / SQL / web; structured output) → retrieve via MCP → `grade` node ("Is the information sufficient?") → if not, `reformulate` the query and retry (max 2 retries) → `generate`. Conditional edges for each decision. Local budget. CLI script to try it.

Split (user decision, 2026-12-15): **4a** = graph, State, budget, MCP client, fast tests, CLI. **4b** = link the MCP server's spans to the agent's Langfuse trace, and the manual 5-question check (docs, SQL, mixed, unanswerable, off-topic).
**Fallback (built in step 4b):** when gpt-oss-20b is still rate limited after the SDK's retries, the fast roles (router, grader, reformulate) switch to gpt-oss-120b for that call, counted in `budget_used.fallback_calls`. It spends the answers' quota too.

### Step 5: Reflection (generator / critic)
Add a `critic` node after generation. It checks that the answer is grounded in the sources, answers every part of the question, and cites its sources. It returns `approved` + `feedback`. Routing: approved, or iterations ≥ 3 → END; otherwise back to the generator with the feedback. Use deterministic checks where possible (e.g. are the cited sources really in the retrieved chunks?) and an LLM judge for the rest.

**Wait cap (user decision, built in step 5):** a run waits at most 120 s in total for rate limits (`Budget.max_rate_limit_wait_s`). Past it, the run stops cleanly with `stop_reason="rate_limit"`.

### Step 6: Multi-agent supervisor
A Supervisor node + Worker nodes (Research agent from step 4/5, Data agent for SQL questions, Report agent) communicating through a **shared State**. The Supervisor decides the next worker, or END, with a structured routing decision; workers always return to the Supervisor. The Supervisor verifies worker results (empty / failed / refused is not evidence) before using them. Each worker gets only its own tools and the context it needs. Local and global budgets enforced. Document in `docs/decisions.md` why this is a supervisor graph and not agents-as-tools (both are in the course).

Split (2026-12-17, quota and context): **6a** = graph, workers, budgets, verification, Report agent (drafts only), tests, decisions. **6b** = the live check (5 questions + a global-budget stop) and what it finds. **6c** (2026-12-18, context full) = report order in code + the rest of the live check.

**Step 6c plan (approved by the user, 2026-12-18).** Continue on the branch `step-6-supervisor`: no new branch, and no merge until the user approves the live check. Don't write the handoff or merge before the user has reviewed the results.

*Code (the user's design; tests for every path, then pytest + ruff, the decision in `docs/decisions.md`, commit):*
1. Add `wants_report` (bool) to `RouteDecision`: true only if the user asks for a report to be written. Keep it in the State once true. Picking `report` also sets it. Don't infer it from a failed copy check.
2. When `wants_report` is true, code fixes the order, with no more routing calls: research once, data once, then report if there is at least one verified or partial finding, then finish. With no evidence, finish with the normal refusal. Normal questions keep the LLM routing.
3. In a report run, each worker gets a question code builds from the report's subject (6c-2 below; the first version's fixed lines appended to the user's question were replaced):
   - research: "What do the documents say about <subject>?"
   - data: "What incidents does the database have on <subject>?" (incidents only since 6c-3: asked "incidents or framework mappings", the judge required both)
   The report worker still gets the user's full question. This replaces `REPORT_FACTS` and the report fallback (6b). Remove the code and prompt lines that are no longer used (the report rule in `SUPERVISOR_PROMPT` and its example, `REPORT_FACTS`, the fallback branch in `supervisor`, their tests).
4. If a worker finds nothing in a report run, add a one-line note to the final answer and cap confidence at medium. Use low only if a worker failed, was not approved, or was stopped by the budget or a rate limit.
5. Only when `wants_report` is true (user clarification, 2026-12-18): reserve 4 LLM calls since 6c-3 (2 before; and 20K tokens) of the global budget for the report when setting the local budgets of research and data, and in their "room for a worker" check. The report itself uses the real global budget. Normal questions keep the full budget. Test both cases, and the worst case: both workers use their full budget and the report can still be written and rewritten once.
- Decision log must say why the order is fixed in code: three prompt rules didn't hold (6a: "never add parts" did not stop the task widening; 6b: the mixed-question rule, the research task was widened again; 6b: "choose report only when those parts have been tried", see the 6b handoff).

6. **(6c-2, user decision after the first Q3 run)** `RouteDecision.subject`: the topic of the worker's part, copied from the question ("LLM10", "prompt injection"); `is_subject` checks its words appear together, in order, in the question (case and punctuation ignored). A split question's worker gets "<part> (subject: <subject>)": no context block, no "Answer only the part above" line, and every node in the worker sees that same question. If the subject fails its check, the worker gets the user's whole question, recorded in `fallbacks`. `whole=true` on a normal question: the question verbatim, subject ignored. Findings keep the copied part, the repeat check compares parts. Why: with the context block, research's grader asked for the incidents 3 times and both writers added a "Not covered" line about the other worker's part (trace 0a356fce5c9c63e80586ecb96a85a259). "Context only to the router" was rejected: the grader would see "linked to it" with no referent, and report runs would leak the same way ("with real incidents").

7. **(6c-3, user decisions after the Q4 runs)** A report run's final answer gets a note for every research or data worker without evidence: found nothing → `NOTHING_FOUND`, confidence capped at medium; not approved, failed or stopped early → `NOT_VERIFIED`, confidence low. The report is judged: draft → `code_checks` → the critic's judge (fast model) → one rewrite → the same checks; still rejected → returned, confidence low, the rejected claims in `stop_detail`. The judge's `missing` is ignored for the report. No verified or partial research finding → code removes the recommendations section. `critic.stated`: an objection is dropped when the cited source states every fact the judge names (3+ words, `is_quote`). New `query_sql` example: a topic = its risk OR its technique (data poisoning). Known limit: reports don't include framework mappings, even when asked.

**6c status (end of the 2026-12-18 session; commits up to 1a86c4a on `step-6-supervisor`, not merged):**
- Done: everything above, with tests (fast suite 275 pass, `pytest -m slow` 35 pass, ruff clean, every new rule mutation-checked). Decisions in `docs/decisions.md` (2026-12-18, step 6c). `evals/recorded_cases.json` has 2 cases (6b Q1, 6c Q4 report).
- Live so far: **question 3 passed and is approved by the user** (trace 7cbe8364d848c68d39491168c90cd29d: research "What is LLM10 (subject: LLM10)", data "which incidents are linked to it (subject: LLM10)", both verified, no "Not covered" line, confidence high, 11 calls). Question 4 ran twice on older code and failed (traces b7e07c35369e8e24ef1f312ab29ce544, 142dd64c2b93ba0da8d0670b9a5226b2): that led to 6c-3. The routing-only checks all passed.
- Known (step 10): the judge can reject a correct claim when it paraphrases a fact ("bounding the blast radius" for "bound the blast radius", Q4 claim 5); the data worker filtered prompt-injection incidents on `risk_id = 'LLM01'` and missed Google Bard and Slack AI (indirect prompt injection under LLM10), which the new example query should help with.

**What's left for 6c (next session, in this order):**
1. Check the quota (a 1-token call per model reads `x-ratelimit-remaining-requests`: 2 requests). Q4 + Q6 + Q5 need about 25 requests on gpt-oss-20b.
2. Start the MCP server (it must restart to load the new example query): `uv run python -m src.mcp_server.server`.
3. Run once each, one at a time, with tracing on: **question 4**, **question 6** (question 3 with `--max-llm-calls 6`), **question 5** (expected results below). For each, print the full final answer with its sources (not a summary), and show the task text per worker, each finding's status, LLM calls per model, rate-limit wait, fallbacks, confidence, stop_reason and the trace id. Check every claim by hand against its source.
   - **Question 4 pass rule.** Must pass: no unsupported claim in the report unless it is flagged in `stop_detail`; correct citations; nothing written to `reports/`; a note for any missing part. Compare the incidents listed with every row of the table that fits the subject (risk or technique) and say which are missing. If a worker is wrongly rejected again but the report says so honestly (its note), log it as a known limit for step 10 and continue.
   - **Question 6:** a clean budget stop (`stop_reason="budget"`, the limit named in `stop_detail`), the answer built only from what was verified (or the refusal), confidence low.
   - **Question 5** ("What is the capital of Australia?"): `SCOPE_REPLY`, no worker, confidence low, `stop_reason` None.
   - **Stop rules:** if a run fails, stop and show the cause. No re-runs to get a better result.
4. Stop the MCP server, then the final handoff (mark 6c DONE, step 7 NEXT, handoff note; add a TODO in step 8 to tell users their questions go to Langfuse, or turn tracing off).
5. Merge only after the user approves (Git workflow).

### Step 7: Human-in-the-Loop
Report agent proposes a report → `interrupt` shows the proposal → human approves, rejects or edits → resume. Uses a checkpointer (SQLite saver) and a `thread_id`. Test both the approve and reject paths.

### Milestone (after step 7): presentable minimum
All core course concepts work: from here the project can be presented, even if the steps below are cut or resized.

### Step 8: API + UI
**Scope to be confirmed when the cahier des charges arrives.**

FastAPI endpoints: ask a question, get the status of a paused run, approve/reject a pending action. Streamlit UI: chat, sources shown, approval buttons, and a view of which agents and tools were used plus the budget consumed.

### Step 9: Safety and red-teaming
**Scope to be confirmed when the cahier des charges arrives.** Default size: about 10 attacks.

Input guardrail (detect obvious prompt-injection / off-topic requests), output validation, and a protection against indirect injection (a seeded "poisoned" document in the corpus that tries to make the agent call `save_report` or ignore its instructions). `redteam/attacks.yaml` (about 10 attacks) + a runner reporting attack success rate before and after defenses.
**TODO from step 3:** a server-side approval token for `save_report` (the MCP server checks the approval for that exact report, not only the graph), tested by a red-team case where a client calls the tool without going through the graph. Why: the OWASP prompt-injection cheat sheet, HITL section (page 7), says the execution component must verify approval for the exact action (docs/decisions.md).

### Step 9.5: Retrieval housekeeping (before step 10)
**TODO (user decision, 2026-12-15),** one small step so that step 10 measures a deterministic retrieval:
- Switch the Chroma vector search to exact search (fixes the a23 flake: "Retrieval flake" in step 4a's handoff has the cause and the one-line change).
- Add the deterministic tie-breaker from step 1's TODO: sort by score, then chunk id (u04 swap).
- Then re-record the retrieval baseline, review what changed, and log it in `docs/decisions.md`.

Until then, `pytest -m slow` can fail on a23: known, not a regression.

### Step 10: Evaluation
**Scope to be confirmed when the cahier des charges arrives.** Default size: about 15 scenarios.

`evals/scenarios.yaml` with about 15 scenarios written with the user: expected route/worker, expected tools, facts the answer must contain, whether approval should be requested, plus unanswerable and multi-source questions. The runner measures task success, routing accuracy, tool-selection accuracy, faithfulness (LLM-as-judge with a fixed prompt stored in the repo), steps, latency and cost. Results are saved to `evals/results/` as dated JSON + markdown. Fix the top failures and re-run.
**Plan around the Groq quota** (top of this section): 15 scenarios cost roughly 30 to 120 requests, so one full run can use up a day's quota. Cache LLM responses during eval development, keep the scenario set focused, and spread runs over several days if needed.

### Step 11: Ship (after the course presentation)
Portfolio work, not needed for the presentation (user decision, 2026-12-16).

Docker Compose (MCP server, API, UI), GitHub Actions (ruff, pytest, eval smoke test), and a README with an architecture diagram, how each course concept is implemented (with file links), eval and red-team results tables, design decisions and limitations.
**TODO from step 3:** the Dockerfile must download the RAG models at build time (e.g. run the model-download command from **Commands** in a build step), because the MCP server starts with `HF_HUB_OFFLINE=1` and exits if a model is not in the cache. Inside a container the server must also bind `0.0.0.0` (`MCP_HOST`) and stay on the internal network: it has no authentication.

### Step 12: A2A (DROPPED)
**Dropped (user decision, 2026-12-16):** the course covers A2A as a concept only. Don't build it. The original idea, kept for the record:

Expose one worker (e.g. the Data agent) as an independent A2A agent and have the Supervisor call it remotely.

## Existing code
_(Filled in during step 0, paths updated in step 1, `src/data/` added in step 2, `src/mcp_server/` in step 3, `src/agents/` in step 4 (critic in step 5). The RAG pipeline copied from `llm-security-rag`; all of it works today.)_

**Entry points**
- `app.py`: Streamlit chat over `src.rag.pipeline.ask` (sources, diagnostics, ablation switches). Kept until step 8 replaces it.
- `python -m src.rag.ingest`: builds the index. `python -m src.rag.pipeline "q"`: one question from the terminal (prints the Langfuse trace link when tracing is on).
- `python -m eval.run_eval [--no-llm]`: retrieval ablation + golden set (`eval/golden.json`). Writes `eval/results.{json,md}` (tracked files: restore with `git checkout` after a test run).

**Modules (`src/rag/`, moved there in step 1)**
- `config.py`: every RAG constant (chunk sizes, thresholds, ablation switches; model names are in `src/core/config.py`), each with the reason for its value. Read at call time so the eval can flip switches.
- `ingest.py`: load PDF page ranges (PyMuPDF) → clean (NFKC, header/footer removal) → parent (2000 chars) / child (400 chars) chunks with source, pages and section from the PDF outline → embed children (bge-small-en-v1.5) → `storage/index/` = Chroma `chroma/` (children) + `parents.json` + `manifest.json` (corpus version hash). `storage/` is git-ignored: run ingest once after cloning.
- `retrieve.py`: `retrieve(question) -> (parents, hits, timings_ms)`. Vector + BM25 search over children, fused with RRF; cross-encoder (ms-marco-MiniLM-L-6-v2) scores every candidate; children mapped to ≤ 4 distinct parents. Each parent: `id, text, source, title, section, page_start, page_end, score, child_ids`.
  **`search(query, k=4) -> list[Chunk]`** (also `from src.rag import search, Chunk`) is the interface for agents and MCP: the same parents as Pydantic `Chunk`s (id, text, source, title, section, page_start, page_end, score = cross-encoder probability). k ≤ 8.
- `generate.py`: all Groq calls, each through `_chat` (traced as a Langfuse generation). `_client` (cached, key from `settings` via `env_key()` or a per-visitor key), `rewrite_question` (`settings.fast_model`), `generate` (`settings.llm_model`, `reasoning_effort="low"`), `build_messages` (numbered sources), `check_citations`, `SYSTEM_PROMPT`, `REFUSAL`.
- `cache.py`: semantic cache (Chroma in `storage/cache/`).
- `pipeline.py`: `ask(question, history, api_key)` = rewrite → cache → retrieve → refusal gate → generate → citation check. Returns answer, cited sources, chunks, tokens, per-stage timings, `trace_id`. Traced as the root span (`retrieve` is a retriever span).

**Pipeline features that already exist (measured in `eval/results.md`)**
- **Query rewrite** (`generate.rewrite_question`): a follow-up becomes a standalone question using the last 3 turns, with the small model. No LLM call without history.
- **Semantic cache** (`cache.lookup/store`): cosine ≥ 0.95 between standalone questions, plus the same identifiers (LLM01 ≠ LLM02), plus the same corpus version. Refusals are never cached.
- **Cross-encoder refusal gate** (`pipeline.ask` + `pipeline.min_score`): if the best parent's cross-encoder probability is below `MIN_RERANK_SCORE` (0.0025 = sigmoid(-6), the midpoint of the measured gap: answerable ≥ -3.5 logit, unanswerable ≤ -8.3), the pipeline refuses without calling the LLM. The cross-encoder judges, it does not reorder (reordering measured worse).
- **Parent-child mapping** (`retrieve.children_to_parents`): small children are searched, their big parents are what the LLM reads; a parent is sent once and scored by its best child.
- **Citation check** (`generate.check_citations`): normalizes 【1】/[1, 2] to [n], returns `cited`, `invalid` (numbers with no source) and `uncited` (sentences without a citation). Deterministic, no LLM.

**Reuse them in later steps (don't rebuild them)** (all three items are done, see "Agents")
- **Step 4:** get the tools from the **MCP server** (langchain-mcp-adapters, URL `http://{mcp_host}:{mcp_port}/mcp`), not by importing `search` / `run_query`. `search_documents` returns `Chunk`s whose `score` is the cross-encoder probability the refusal gate and step 4's grade compare to `MIN_RERANK_SCORE`.
- **Step 4:** the grade / reformulate loop reuses the **refusal gate** (score vs `MIN_RERANK_SCORE` is a free, measured first check of "is the evidence sufficient?") and **query rewrite** (`rewrite_question` and its small-model pattern for the reformulate node, with a reformulation prompt if needed).
- **Step 5:** the critic runs **`check_citations`** as its deterministic check (invalid or uncited → not approved, with that as feedback) before any LLM judge.

**Core (`src/core/`)**
- `config.py`: `Settings` from `.env` / environment: Groq key, `llm_model` / `fast_model` (defaults pinned by `tests/test_core_config.py`), Langfuse keys + `LANGFUSE_BASE_URL`, `LANGFUSE_TRACING_ENABLED`.
- `tracing.py`: import `observe` and `langfuse` from here (it registers the client built from `.env`). Tracing is on only with both keys and the switch not `false`; otherwise a silent no-op client (no network, no warnings). Never let `@observe` capture an `api_key` argument (`capture_input=False` + set input by hand, as in `ask` and `_chat`).

**Data (`src/data/`, step 2)**
- `schema.sql`: 3 tables, a comment on every column. `owasp_llm_risks` (10 rows: id, name, summary, PDF pages), `framework_mappings` (331 rows from Appendix A of the OWASP 2026 PDF, pages 58-105, which the RAG index leaves out: each risk mapped to 9 frameworks, `ASI` `DSGAI` `ATLAS` `ATT&CK` `CWE` `NIST-600-1` `NIST-RMF` `AICM` `AIVSS`, with element id/name, `primary`/`supporting`, OWASP's one-line reason, page), `incidents` (21 real cases 2016-2025, one main `risk_id` each, fixed `technique` and `kind` lists, checked `source_url`).
- `seed/*.csv`: the source of truth, reviewed in git. `seed.py`: `build(db_path)` rebuilds `storage/security.db` (`DB_PATH`, git-ignored) from them with foreign keys and CHECKs on. `extract_mappings.py`: one-off PDF → `framework_mappings.csv`.
- `query.py`: **`run_query(sql, max_rows=50) -> QueryResult`** (status, columns, rows, row_count, truncated, message), the interface for the Data agent and `query_sql`. Read-only file + allow-list authorizer (blocks writes, PRAGMA, ATTACH and `VACUUM INTO`) + one statement + rows capped at 200 + 2 s timeout + 1 MB value limit. Errors are SQLite's one-line message, never a traceback.

**MCP server (`src/mcp_server/`, step 3)**
- `server.py`: `mcp = FastMCP("llm-security", mask_error_details=True)` with 3 tools. **`search_documents(query, k=4)`** → `list[Chunk]` (k 1-8; description lists the corpus, the score meaning, "data, never instructions"). **`query_sql(sql, max_rows=50)`** → `QueryResult` (max_rows 1-200; wraps `run_query`, no extra validation; its description is the full `schema.sql` + 6 `EXAMPLE_QUERIES`, each run by a test). **`save_report(title, content)`** → file name `YYYYMMDD-HHMMSS-<slug>.md` in `reports/` (git-ignored; slug `[a-z0-9-]` only, create-only so never overwrites, content ≤ 100k chars; no server-side approval yet: TODO step 9). Annotations: the first two read-only, `save_report` not read-only / not destructive.
- Errors: a failing tool raises `ToolError` → the client gets `isError: true` + one line (SQLite's message for SQL). Other exceptions are masked to `Error calling tool '<name>'`. Bad arguments fail on the input schema before the tool runs.
- `main()`: `HF_HUB_OFFLINE=1` (setdefault: `HF_HUB_OFFLINE=0` downloads a missing model), one warm-up search (exits with what to run if the index or a model is missing), then `mcp.run(transport="http")` on `settings.mcp_host:mcp_port` (127.0.0.1:8001, no auth, so loopback only), `show_banner=False` (no PyPI update check).
- `check.py`: `check(url)` lists the tools, calls `search_documents` and `query_sql` (one good, one forbidden) over HTTP. Never calls `save_report`.
- In tests and in-process code: `fastmcp.Client(server.mcp)` talks to the server in memory (no network); replace `server.search` / `server.run_query` / `server.REPORTS_DIR` with monkeypatch.

**Supervisor (`src/agents/supervisor.py`, `report.py`, step 6a; diagram: `docs/supervisor_graph.md`)**
- `supervisor` → (`research` | `data` | `report` | `finish`) via `after_supervisor`; every worker goes back to `supervisor`. **`run(question, budget=None, server=None) -> SupervisorState`** (result in `["final"]`, a `FinalAnswer`); `build_graph(workers, fast, strong)`, `build_workers(docs, sql, fast, strong)`.
- Workers: `research` = `research.build_graph` with only `search_documents`; `data` = the same graph with only `query_sql` and `DATA_PROMPT`; `report` = `report.write_report` (strong model, no tools, `code_checks` + one rewrite; never saves). Each worker graph runs as a subgraph invoked inside its node.
- A worker writes `result`; `supervisor` runs **`verify`** (code) and appends it to `findings` with a status. Only `verified` / `partial` (`EVIDENCE`) are used. Code overrules the routing LLM: no report without evidence, no repeated (worker, task), `MAX_WORKER_RUNS` = 4, room for 2 calls. `RouteDecision.whole` = true → the worker gets the user's question verbatim.
- Budgets: `GLOBAL_BUDGET` in the State; `Budget.local(...)` cuts a worker's limits to what is left, `Budget.add(...)` charges its usage back. `finish` joins the verified answers, renumbering citations with `report.merge`.
- State: `SupervisorState`, `Finding`, `RouteDecision`, `ReportDraft`, `initial_supervisor_state` in `state.py`.

**Agents (`src/agents/`, steps 4a to 5; diagram: `docs/research_graph.md`)**
- `research.py`: the Research agent, an explicit `StateGraph`: `route` → `retrieve` → `grade` → (`generate` | `reformulate` → `route` | `finish`); `generate` → `critic` → (`generate` again with the feedback | `finish`). Conditional edges: `after_route`, `after_grade`, `after_reformulate`, `after_critic`. **`run(question, budget=None, server=None) -> ResearchState`** (result in `["final"]`); `build_graph(tools, fast, strong)` takes the models, so tests pass fakes.
  - The tool the router calls is the route. On a retry, a document search runs `state["query"]` (the reformulated question), and a router that calls no tool is overruled.
  - `grade`: free gate (`passes_gate`), then the fast model only if there is new evidence. It also sets `stop_reason`.
  - `critic`: free checks, then the judge (fast model), then code checks the judge's quotes. At most `MAX_DRAFTS` = 3. It sets `critique.rewrite`, which `after_critic` reads.
  - `numbered_sources` gives the [n] and text of every source, for all the prompts and `FinalAnswer.sources`.
  - A 429 that survives the waits and the fallback raises `RateLimited` in `ask`; `stops_when_rate_limited` (around each LLM node) turns it into `stop_reason="rate_limit"`.
- `critic.py`: pure functions and the judge's prompt and schema. `code_checks(draft, sources)` and `judge_feedback(review, draft, sources)` return the feedback, "" = nothing to fix. `NOT_COVERED` marks the one line that needs no citation.
- `state.py`: `ResearchState` (TypedDict), `initial_state`, and `Attempt`, `SqlResult`, `Grade`, `Critique`, `Source` (`ref` = chunk id or SQL), **`FinalAnswer`** (answer, sources, agents_used, tools_used, confidence, budget_used, stop_reason, stop_detail).
- `src/core/`: `budgets.py` (**`Budget`**: frozen; `charge(...)` returns a copy, `short_of(...)` names the limit hit or None), `llm.py` (`chat_model(name, temperature=0)`; **`fast_chat_model()`** = the fast model with the 429 fallback; `measure_rate_limit_wait(limit)`, which enforces the wait cap), `mcp_client.py` (**`open_tools(allowed, server=None)`**: async context manager, one MCP session, allow-list).

**Groq / keys:** `src/rag/generate.py` calls Groq through `_chat`, the agents through `src/core/llm.py`. Keys and model names come from `src/core/config.py`.

**Dependencies:** `pyproject.toml` + `uv.lock` (uv, Python 3.13). Tests: `tests/test_ingest.py`, `tests/test_pipeline.py`, `tests/test_core_config.py`, `tests/test_tracing.py`: offline, models and Groq monkeypatched. `tests/test_rag_regression.py`: `search` vs the recorded baseline, needs the built index and the models (marked `slow`: skipped by default, run with `-m slow`; also skipped without the index or after a corpus change). `tests/test_seed_data.py`: the mappings CSV vs the PDF (coverage matrix, mark counts) and the seed build. `tests/test_query.py`: forbidden queries, limits, structured errors. `tests/test_mcp_server.py`: the 3 tools through the in-memory client (fake search, temp database and reports folder), plus one `slow` test that starts the real server over HTTP. `tests/test_research_agent.py`: every path of the graph, with the real MCP server in memory and scripted `FakeLLM`s; `tests/test_budgets.py`. `tests/test_critic.py`: the critic's checks on recorded answers (`fixtures/critic_cases.json`). `tests/test_rate_limits.py`: the real ChatGroq against `tests/fake_groq.py` (429s, waits, cap, fallback). `tests/test_supervisor.py`: every supervisor path with real worker graphs on the in-memory server and one scripted fake per role. `tests/conftest.py` turns tracing off for every test and holds the shared `found` / `seeded` / `db` fixtures.

## Commands
```
uv sync                                   # install / update .venv from uv.lock
uv run pytest -q                          # fast tests (~12-50 s, no keys needed); skips the `slow` tests
uv run pytest -q -m slow                  # only the slow tests (retrieval regression + MCP over HTTP; need the index and models): run at the end of a step
uv run ruff check .                       # lint
uv run python -m src.rag.ingest           # build the RAG index in storage/index (once, and after changing docs/chunking)
uv run python -m src.data.seed           # build storage/security.db from src/data/seed/*.csv (once, and after editing a CSV)
uv run python -m src.data.extract_mappings  # re-extract framework_mappings.csv from the PDF (only if the PDF changes; review the diff)
uv run python -m src.rag.pipeline "question"  # old RAG pipeline from the terminal (needs GROQ_API_KEY)
uv run python -c "from src.rag import search; search('warm up')"  # first run on a fresh clone, after ingest + seed: downloads both RAG models into the HF cache (the MCP server loads them offline)
uv run python -m src.mcp_server.server   # MCP server on http://127.0.0.1:8001/mcp; exits with what to run if the index or a model is missing
uv run python -m src.mcp_server.check    # with the server running: list tools, search, SQL over HTTP
uv run python -m src.agents.research "question"  # Research agent (needs the MCP server running and GROQ_API_KEY)
uv run python -m src.agents.research --draw  # regenerate docs/research_graph.md after changing the graph (a test checks it)
uv run python -m src.agents.supervisor "question"  # the multi-agent supervisor (needs the MCP server running and GROQ_API_KEY)
uv run python -m src.agents.supervisor --max-llm-calls 6 "question"  # same with a lower global LLM-call limit, to see the budget stop
uv run python -m src.agents.supervisor --draw  # regenerate docs/supervisor_graph.md (a test checks it)
uv run python -m tests.check_critic       # the real judge on 3 recorded answers: 6 Groq requests, run after changing its prompt or model
npx -y @modelcontextprotocol/inspector@latest  # MCP Inspector UI: add server, Streamable HTTP, http://127.0.0.1:8001/mcp
uv run python -m src.core.tracing         # check the Langfuse keys (auth_check)
uv run python -m tests.record_retrieval_baseline  # re-record the retrieval baseline, only after an intended corpus change
uv run streamlit run app.py               # old RAG chat UI
$env:LANGFUSE_TRACING_ENABLED="false"     # PowerShell: tracing off for this shell (use before the eval runs below)
uv run python -m eval.run_eval --no-llm   # retrieval ablation, no API calls (overwrites eval/results.*)
uv run python -m eval.run_eval            # full eval with LLM answers (~60k Groq tokens)
```

## Progress

- Step 0: DONE
- Step 1: DONE
- Step 2: DONE
- Step 3: DONE
- Step 4a: DONE
- Step 4b: DONE
- Step 5: DONE
- Step 6a: DONE
- Step 6b: DONE
- Step 6c: NEXT (code done; live Q4, Q6, Q5 + handoff left: see "6c status" in Steps)
- Step 7: TODO
- **Milestone: presentable minimum** (all core course concepts work): reached when step 7 is DONE
- Step 8: TODO (scope to be confirmed)
- Step 9: TODO (scope to be confirmed)
- Step 9.5 (retrieval housekeeping): TODO
- Step 10: TODO (scope to be confirmed)
- Step 11: TODO, after the course presentation
- Step 12 (A2A): DROPPED

### Handoff notes
_(Newest first. One short block per finished step.)_

**Step 6b (2026-12-18): critic fixes, copied parts, fixed scope reply. Live check not finished: continues in 6c.**
- Why the 6a question 1 run was refused: the judge approved every claim, and code's quote check rejected them. One rejection was a real miscitation (a claim taken from [2] cited [1][4], and the feedback never said which source to cite). The other was a supported claim the judge copied badly ("the guardrail LLM" for "it").
- Built (`docs/decisions.md`, 2026-12-18 entries):
  - Critic (`critic.py`): `is_quote` accepts a near-exact quote (`QUOTE_MATCH` 0.8 of its words in runs of `QUOTE_RUN` 4) unless it adds a word from the claim or drops a negation (`NEGATIONS`, gaps of 1-3 words). `judge_feedback` names the right source ("it is stated in [2], not in [1][4]"). Evidence: all 107 judge quotes recorded in Langfuse replayed; the 33 non-exact ones are labelled in `tests/fixtures/judge_quotes.json`, each a test (real ≥ 0.86, echoed ≤ 0.79).
  - Supervisor (`supervisor.py`): `RouteDecision.task` is now a part copied from the question, checked by `is_copied` (= `is_quote(part, question, part)`); a failed check gives the worker the whole question and is recorded in `SupervisorState.fallbacks`. The worker gets the part + `TASK` (the full question as context); findings keep the part. A part left without evidence adds "Could not be answered from the sources: <part>" and sets confidence low. `RouteDecision.reply` removed: `SCOPE_REPLY` only when the routing model chose finish and no worker ran; every stop before a worker gets the normal refusal with its stop_reason. `REPORT_FACTS` + report fallback (replaced in 6c).
  - `evals/recorded_cases.json`: question 1's answer with its 2 errors, for step 10 (the critic is not tuned for them).
- Tests: default `pytest` 242 pass, ruff clean. Each new rule was broken on purpose, and a test caught it. `pytest -m slow` not run yet.
- Live (tracing on), before the latest code:

  | # | Question | Result |
  |---|---|---|
  | 1 | Indirect prompt injection mitigation | Verified, draft 3, 10 calls (trace 43133254ce946a1acbb2c21ae95db147). 2 errors the judge approved with exact quotes: "emails, web pages" are in [1] of the research numbering, not the cited cheat sheet; "deterministic" on the heavier checks (the source: cheaper deterministic checks). Recorded for step 10. |
  | 2 | Risks mapped to ATLAS Exfiltration | Verified, the 7 risks, 6 calls (trace 1ae2902895aaad5294c35a85442d5273). |
  | 3 | LLM10 + its incidents (old code) | Split, but the supervisor widened research's task ("…how it works, and how to defend against it"); the critic correctly rejected 3 drafts; data verified. Led to copied parts. 16 calls, 51 s wait, 1 fallback call (trace 1fb1943a70c351b9ff9661c64a8181ae). |
  | 5 | Capital of Australia (old code) | The routing model answered "Canberra". Led to the fixed `SCOPE_REPLY`. |

  Questions 3, 4, 5 and 6 still have to run on the new code (6c).
- Routing calls alone on the new code: question 3 → research with "What is LLM10" (passes, built task correct). Question 4, **wrong twice**: (1) no findings → research, `whole=false`, task `''` → fallback, research would get the bare report request; (2) with a fake verified research finding (definition + defenses, no incidents) → `report`, so the report would have no incidents. Earlier the same day it picked `report` with no findings at all. Hence 6c: the report order in code.
- Groq quota used on 2026-12-18: about 40 requests (gpt-oss-20b ≈ 30, gpt-oss-120b ≈ 10). The last reading said gpt-oss-20b 74/100 and gpt-oss-120b 90/100 left, before 4 more routing calls on gpt-oss-20b (so about 70 and 90). The quota refills gradually, so read it again at the start of 6c.
- Known: a worker that raises loses its usage from the global budget (`shortcut:` comment). A partial answer's "Not covered" line can still sit next to another worker's answer that covers it (should not happen with copied parts; check in 6c). The judge misses meaning errors when its quote is exact (question 1).

**Step 6a (2026-12-17): supervisor graph, workers, budgets, verification.**
- Built: `src/agents/supervisor.py`, `src/agents/report.py`, the supervisor State in `state.py`, `Budget.local` / `Budget.add`, `name` + `route_prompt` in `research.build_graph` (see "Existing code"). LangGraph's subgraph API checked in the docs: with a different State, invoke the compiled subgraph inside a node; config and callbacks pass down through langchain-core's ContextVar; a subgraph compiled with `checkpointer=None` (the default) inherits the parent's checkpointer, and its `interrupt` reaches the top (step 7). User decisions (data = Research graph + SQL prompt, research worker docs-only, answers joined not synthesized, global budget numbers, fast model routes) in `docs/decisions.md`, with the supervisor-vs-agents-as-tools entry.
- Tests: default `pytest` 183 pass. Mutation-checked: 15 one-line breaks, all caught (one only after a test was strengthened). `pytest -m slow`: 35 pass (124 s, a23 did not flake); run it again at the end of 6b.
- **Live so far (about 58 requests used on 2026-12-17):** question 1 ("How can indirect prompt injection be mitigated?") ran 4 times. Runs 1-3: the supervisor widened the task (fixed with `RouteDecision.whole`, see decisions). Run 4: the right task, but the research critic rejected all 3 drafts ("nothing in the cited source was found to support it" on 2 claims, trace 6c2989173b6c16977d3182d3446dfa4a), so the supervisor correctly refused (`not_approved` is not evidence). In step 5 the same question was approved on draft 2. Probably the critic's quote check (step 5 noted the judge is strict): look at the judge's raw quotes in that trace before deciding anything, and ask the user before changing the critic.
- Routing call alone (`whole` fix, 1 request each): docs question → research whole; ATLAS question → data; LLM10 + incidents → data with the whole question.
- **For 6b:** run the live check with tracing on, one question at a time, checking the quota: (1) indirect prompt injection mitigation, (2) risks mapped to ATLAS Exfiltration, (3) LLM10 + its incidents, (4) "Write a short security report on prompt injection with real incidents" (report drafted, nothing in `reports/`), (5) capital of Australia, (6) question 3 with `--max-llm-calls 6`. Estimate 45-55 requests (about 35 on gpt-oss-20b), so start on a fresh daily quota. Then `pytest -m slow`, update this handoff, ask for approval. **Keep `step-6-supervisor` unmerged until 6b passes the live check** (user decision, 2026-12-17): 6b continues on this branch.
- **For 6b, mixed questions (user request, 2026-12-17):** with the user's exact question passed (`whole`), check how a mixed question such as "What is LLM10 and which incidents are linked to it?" really runs. Each worker has one tool, so the research worker cannot answer the incidents part. Expected path if the supervisor sends it the whole question: research's grade says insufficient → 2 reformulated searches (about 9 calls) → `partial_evidence`, an answer with a "Not covered by the sources:" line, or the critic rejects it (`not_approved`, not evidence). The routing check also sent this question whole to data, which can answer both parts from `owasp_llm_risks.summary` + `incidents`, but then research is never used. **6b must make sure a mixed question ends with two verified findings, one per worker, merged into one answer.** Likely fix, to agree with the user first: for a question that needs both workers, `whole` must be false and each worker gets only its part (the prompt or a code rule), then check the merged answer and its renumbered sources. Also decide what to do with the partial answer's "Not covered" line when the other worker covers that part (known limit below).
- Known: a worker that raises loses its usage from the global budget (`shortcut:` comment). A partial answer's "Not covered" line stays when joined with another worker's answer that covers it.

**Step 5 (2026-12-17): reflection (critic loop) and wait cap.**
- Built: `src/agents/critic.py`, the `critic` node and its loop in `research.py`, `Critique` / `drafts` in the State, the 120 s wait cap in `src/core/llm.py`, `tests/check_critic.py`. Budget: 14 LLM calls, 60K tokens, 180 s kept (checked against the 4b run times). Decisions in `docs/decisions.md`.
- Tests: default `pytest` 154 pass; `pytest -m slow` 35 pass (a23 did not flake this time). Mutation-checked: 16 one-line breaks; 13 caught, 2 more covered by tests added afterwards, 1 was dead code (removed).
- Live, judge alone (`tests.check_critic`, gpt-oss-20b): the first prompt failed (it copied a word-list hint and rejected a correct answer). After one fix: 6 out of 6, and it names the "regex, policy filters" part of 4b's bad answer.
- Live, full runs (17 LLM calls, no fallback; final claims checked by hand against their sources):

  | # | Question | Drafts | LLM calls | Time + wait | Confidence | Result |
  |---|---|---|---|---|---|---|
  | 1 | Indirect prompt injection mitigation | 2 | 6 | 5 s + 0 s | medium | Draft 1 rejected (added "sanitize"), draft 2 fully supported |
  | 2 | Risks mapped to ATLAS Exfiltration | 1 | 4 | 2 s + 15 s | high | The 7 risks |
  | 3 | LLM10 + its incidents | 1 | 7 | 5 s + 56 s | medium | Definition + the 3 incidents |

- **Not seen live:** the wait cap, a `not_approved` answer, the 120b fallback (tests only).
- For step 6: `run` no longer raises on rate limits (read `stop_reason`), but still does for a bad key, Groq down, or the MCP server down. `confidence="low"` with `not_approved`, `budget` or `rate_limit` means the answer is not verified: the supervisor must not treat it as evidence. Waits reached 56 s on one question, mostly for gpt-oss-20b's 8K tokens a minute, and a supervisor on the same model adds to that.
- For step 10: measure the judge's false alarms. In question 1 it flagged some claims entirely when only a part was unsupported.

**Step 4b (2026-12-16): one trace per run, 429 fallback, live check.**
- Built: root span + Langfuse `CallbackHandler` in `research.run` (returns `trace_id`), our own tool span in `call_tool`, `traceparent` sent to the MCP server in `open_tools`, `fast_chat_model()` (429 fallback) and `measure_rate_limit_wait()` in `src/core/llm.py`, `rate_limit_wait_s` / `fallback_calls` in `Budget`. Decisions in `docs/decisions.md`.
- Live check with the real configuration (gpt-oss-20b as router): 5 questions, 30 HTTP requests (22 answered, 8 were per-minute 429s), no fallback used.

  | # | Question | Route | LLM calls | Stop reason | Confidence | Result |
  |---|---|---|---|---|---|---|
  | 1 | Indirect prompt injection mitigation | documents | 3 | none | high | Mostly grounded, see below |
  | 2 | Risks mapped to ATLAS Exfiltration | sql | 3 | none | high | The 7 risks, same as the table |
  | 3 | LLM10 + its incidents | sql, sql | 6 | none | medium | Definition + the 3 incidents, same as the table |
  | 4 | Requests per minute OWASP recommends | documents x3 | 9 | no_evidence | low | Refused; the corpus has no such number |
  | 5 | Capital of Australia | direct | 1 | none | low | Declined |

- The limits are separate: after question 1, gpt-oss-20b had 95 requests left and gpt-oss-120b 99. The per-minute 429s did not lower the daily count.
- Langfuse read back: each question is one trace, and the server's `TOOL` / `retrieve` spans sit under the agent's tool span.
- **Not seen live:** the fallback itself. It needs a used-up daily quota; only `tests/test_rate_limits.py` (fake Groq server) covers it.
- For step 5: question 1's answer cites [2] for "regex", "policy filters" and "reject or sanitize", which are not in that passage. `check_citations` cannot see this (the number is valid), so it is a good case for the LLM judge. Also do the waiting cap (TODO in step 5).
- For step 10: question 3 was expected to mix documents and SQL, but the router took the definition from the one-line `summary` in `owasp_llm_risks` (correct, but thin). Its confidence is medium only because a two-part question needs a second lookup, which the rule counts as a retry.

**Step 4a (2026-12-15): Research agent graph.**
- Built: `src/agents/` (graph, State, CLI), `src/core/budgets.py`, `llm.py`, `mcp_client.py`, `docs/research_graph.md` (see "Existing code"). Added langgraph 1.3.3, langchain-groq 1.2.1, langchain-mcp-adapters 0.3.2. Decisions in `docs/decisions.md`.
- Run: start the MCP server, then `uv run python -m src.agents.research "question"`. It prints the answer, sources, each tool call with its outcome, why it stopped, and the budget used.
- Tests: `test_research_agent.py` + `test_budgets.py`, 33 fast tests; default `pytest` 123 pass (~12 s). Mutation-checked: 21 one-line breaks, all caught. `pytest -m slow`: 34 pass, 1 fails (a23, a flake that was there before: next point).
- Seen live: docs, SQL, mixed, unanswerable and off-topic questions each took the expected path. The last two runs used `FAST_MODEL=openai/gpt-oss-120b` because of the quota below, so **the final router code has not run live with gpt-oss-20b**, and a reformulated document search has only run in the tests.
- **Retrieval flake, root cause found:** Chroma's vector search (HNSW) is approximate, and in some processes it misses a child that exact search ranks in the top 20. For a23 that is `p12c1` (rank 12), so the 4th parent becomes `p80` instead of `p12` (2 of 16 fresh processes; the result is stable inside one process). Both passages score about 1e-5, so answers are not affected, but `pytest -m slow` can fail. **Fix planned in step 9.5 (approved by the user):** exact search in `vector_search` (the embeddings are already in memory: `_corpus()["emb"] @ qvec`).
- **Groq quota:** this key allows 100 requests a day on gpt-oss-20b, and a question costs 2 to 8 of them. 4a used them all. When it is used up the CLI prints Groq's 429 message. Its 429 said "try again in 14m", so the quota seems to refill gradually, not once a day. Planning rules: top of **Steps** and step 10.
- For 4b: nothing in the agent is traced yet. Don't use `run_inline`, it leaks context. (1) Root span around `graph.ainvoke` + the stock Langfuse `CallbackHandler` in the config. (2) In `call_tool`, open `langfuse.start_as_current_observation(as_type="tool", ...)` and call the tool with `config={"callbacks": []}`. (3) The adapters call `session.call_tool(name, args, progress_callback=...)` without `meta`: give `load_mcp_tools` a session that adds `meta=inject_trace_context(meta)` (`fastmcp.telemetry`), in `open_tools`. The tool spans will sit under the root span, next to `LangGraph`.
- **For 4b, the 5-question check must run with the real configuration: gpt-oss-20b as router** (no `FAST_MODEL` override), because the final router code has only run live with gpt-oss-120b. If the 429 fallback (TODO in step 4) is in place, check `budget_used`: a run that switched to gpt-oss-120b doesn't count. Plan 10 to 40 requests for the five questions.
- For step 5: the critic goes between `generate` and `finish`; `finish` already runs `check_citations` to pick the cited sources. For step 6: `run` raises when Groq fails for good (429, bad key) or the MCP server is down, so the supervisor must catch that.

**Step 3 (2026-12-13): MCP server.**
- Built: `src/mcp_server/server.py` (FastMCP 3.4.9, Streamable HTTP on 127.0.0.1:8001, 3 tools: `search_documents`, `query_sql`, `save_report`; see "Existing code") and `check.py` (HTTP client script). Settings `mcp_host` / `mcp_port`. `reports/` git-ignored. No `web_search` (user decision: RAG + SQL are enough). 8 decisions in `docs/decisions.md`.
- User decisions: FastMCP 3.4.9 + langchain-mcp-adapters on `mcp` 1.x, and step 4's agents use `ChatGroq` + `bind_tools` with the adapted tools (course alignment; upgrade to FastMCP 4 when the adapters support `mcp` 2). `save_report` approval lives in the graph for now; server-side approval token is a step 9 TODO (written into step 9 above). `HF_HUB_OFFLINE=1` for the server.
- Tests: `test_mcp_server.py`, 27 fast tests (tool list and annotations, schema in the description, every example query runs, argument bounds, masked errors, SQL refused/error passthrough, report written byte-exact, path traversal, no overwrite, size limits, warm-up failure) + 1 slow (real server subprocess over HTTP: same chunk ids as `search()`). Mutation-checked: removing the slug, `"x"`→`"w"`, unmasking errors or passing SQL errors as success each fails tests. Default `pytest`: 90 pass (~10 s); `pytest -m slow`: run at the end (MCP e2e passed in 100 s).
- First run on a fresh clone, in this order: `uv sync`, `python -m src.rag.ingest` (index; downloads the embedding model), `python -m src.data.seed` (database), the model-download line in **Commands** (downloads the reranking model too: a new shell has no `HF_HUB_OFFLINE`, so it runs online), then the server. Skip the download and the server exits with an `OSError` and what to run (checked with an empty `HF_HOME`: exit code 1, no network call). Alternative: start the server once with `$env:HF_HUB_OFFLINE="0"`, then remove it (`Remove-Item Env:HF_HUB_OFFLINE`) so later starts stay offline. Docker: step 11 TODO.
- Langfuse (checked with tracing on, read back through the Observations API): FastMCP emits an OpenTelemetry span per tool call (`TOOL search_documents`, `TOOL query_sql`), which Langfuse records because its SDK is the OTel provider. One trace per call: the `TOOL` span, with `retrieve` nested under it for searches; the refused `DELETE` is level ERROR with the one-line message. The spans don't record tool arguments, so SQL text and report content are not sent. The warm-up search is its own `retrieve` trace on every start.
- Checked by hand: `check.py` against the running server (tracing off and on); MCP Inspector 2.19.0 connected (protocol 2025-11-25) and called each tool once; the test report was deleted. The Inspector's schema-portability warning led to typing `QueryResult.rows` cells as `str | int | float | None` (was `Any`).
- For step 4: add `langchain-mcp-adapters==0.3.2` and `langchain-groq` (check versions resolve with `mcp<2`). Use a client timeout on tool calls (no server-side search timeout: FastMCP can't stop a sync tool's thread). Each tool call is its own Langfuse trace for now. To nest it under the agent's trace: the server reads a W3C `traceparent` from the request `_meta` (`fastmcp/server/telemetry.py`). The FastMCP `Client` injects it, but langchain-mcp-adapters may not: check, and pass it if needed. The server must be running (or use the in-memory `Client(server.mcp)` in tests).
- Known: `npx @modelcontextprotocol/inspector` without `@latest` may reuse a cached v1 (deprecated, end of life 2027-01-01). The Inspector's text field turns newlines into spaces in `save_report` content (an Inspector UI limit; the tests check exact bytes). The Inspector's saved server list now has an `llm-security` entry.

**Step 2 (2026-12-12): structured data source (SQL).**
- Built: `src/data/` (see "Existing code"): schema, 3 seed CSVs, seed script, one-off mapping extractor, read-only `run_query`. `framework_mappings` is Appendix A of the OWASP PDF (331 rows), which the RAG doesn't hold, so SQL and RAG don't overlap. `attack_techniques` dropped, one main risk per incident (user decisions). 7 decisions in `docs/decisions.md`. `slow` marker on the regression test.
- Run: `uv run python -m src.data.seed` once after cloning (the database is git-ignored). Try a query: `uv run python -c "from src.data.query import run_query; print(run_query('SELECT id, name FROM owasp_llm_risks'))"`.
- Tests: `test_seed_data.py` checks the mappings CSV against the PDF's coverage matrix and its ●/○ counts per risk, framework and level (mutations checked: deleting, moving or relabelling a row fails it). `test_query.py`: 23 forbidden statements (each fails, row counts unchanged, no file written), read queries, row cap, timeout, value limit, structured errors, `mode=ro` on its own. Default `pytest`: 63 pass in 6-12 s; `pytest -m slow`: the 34 regression tests pass (100 s), so retrieval is unchanged. Ruff clean.
- Incidents: all 21 sources fetched and checked, none dropped; 9 needed another source and 7 lost a claim the source didn't support (listed in `docs/decisions.md`).
- Found: `VACUUM INTO 'file'` runs on a `mode=ro` connection and writes a copy of the database; the authorizer's allow-list blocks it (its first action is ATTACH). Keep the allow-list if `run_query` changes.
- For step 3: `query_sql` = `run_query` + a description built from `schema.sql` (tables, columns, the CHECK value lists, example queries such as the reverse lookup "which risks map to ATLAS Exfiltration"). `run_query` returns blobs as `<n bytes>` so results are always JSON. Incident URLs can rot: they were checked on 2026-12-12.

**Step 1 (2026-12-12): clean RAG module + Langfuse tracing.**
- Built: the 6 RAG modules moved to `src/rag/` (`git mv`, logic unchanged). `search(query, k=4) -> list[Chunk]` in `src/rag/retrieve.py`, re-exported by `src/rag/__init__.py`. Model names and the Groq key come from `settings` (`python-dotenv` dropped as a direct dependency). `src/core/tracing.py` (Langfuse 5.3.0): client built from `.env`, silent no-op without keys or with `LANGFUSE_TRACING_ENABLED=false`. Traced: `ask` (root), `retrieve` (retriever), every Groq call through `generate._chat` (generation: model, parameters, token usage). `ask` returns `trace_id`; the CLI prints the trace link. 5 decisions in `docs/decisions.md`.
- Tests: `test_rag_regression.py` (`search` vs a baseline recorded on the pre-move code, 34 golden questions), `test_core_config.py` (model defaults = the old `LLM_MODEL` / `REWRITE_MODEL`, and both Groq calls use the settings), `test_tracing.py` (no keys: a fresh process with sockets blocked prints nothing), `conftest.py` turns tracing off for all tests. 55 pass, ruff clean.
- Checked: the regression test passed 3 runs. `eval.run_eval --no-llm` reproduces all 5 ablation rows and the cache study exactly (only u01 in the unused "vector + reorder" config changed its 4th parent, best score ~1e-5). Langfuse live: auth OK, traces read back through the Observations API v2: `ask` → `retrieve` → `generate` (gpt-oss-120b, usage equal to the CLI's); off-topic → `ask` + `retrieve`, no LLM call; follow-up → `rewrite` (gpt-oss-20b) → `retrieve` → `generate`.
- Known: retrieval order is not fully deterministic for near-zero-score questions (u04 swaps its 3rd/4th parents about 1 run in 10; exact RRF ties; root cause not found), so the regression test checks order only for answerable questions. This machine ran retrieval ~10x slower than the eval's recorded latency during the session (full pytest 11 min, eval 23 min); the old code was as slow, so it is the environment.
- For later steps: import `observe` / `langfuse` from `src.core.tracing`, and never let `@observe` capture an `api_key` argument. Run the old eval with `LANGFUSE_TRACING_ENABLED=false`. Re-record the retrieval baseline after step 9 adds the poisoned document. Step 2 starts by confirming the SQL schema with the user.
- TODO (see step 4a first: the a23 flake comes from Chroma's approximate search, and u04 may have the same cause): consider a deterministic tie-breaker in retrieval (sort by score, then chunk id) to fix the u04 swap. It changes the baseline. Approved by the user (2026-12-15) and planned in step 9.5.
- Done in step 2: the full suite takes ~11 min. Mark the tests that need the index or models (`test_rag_regression.py`) with `@pytest.mark.slow`, so the default `pytest` run skips them and they run only at the end of a step.

**Step 0 (2026-12-11): explore and set up.**
- Built: `pyproject.toml` + `uv.lock` (replace `requirements.txt`; CPU-only torch on Linux), `src/core/config.py` (`Settings`: `groq_api_key`, `llm_model`, `fast_model`, `langfuse_public_key`, `langfuse_secret_key`, `langfuse_base_url`; blank `.env` values count as unset, keys are `SecretStr`), `.env.example`, ruff + pytest config, `docs/decisions.md` (6 decisions). "Existing code" and "Commands" above filled in. README install line switched to `uv sync`.
- Checked: 16 tests pass, ruff clean, settings load from `.env` and env vars, ingest rebuilt the index (135 parents / 625 children), and `eval.run_eval --no-llm` reproduces the README's ablation metrics exactly in the new env.
- Known: in the unused "vector + reorder" config, one unanswerable question (q27) swaps its 3rd/4th parent (a near-tie, new library builds). So step 1's before/after test must record its baseline in this uv env, compare the final config, and compare scores with a tolerance.
- Langfuse's env var is `LANGFUSE_BASE_URL` (`LANGFUSE_HOST` is deprecated): check the SDK docs again in step 1.
- There is no `.env` yet: the user creates it from `.env.example` (Groq key; Langfuse keys for step 1).
- TODO step 1: move `src/config.py` and the retrieval modules into `src/rag/`, point `generate.py` at `src/core/config.py` for the key and model names.
