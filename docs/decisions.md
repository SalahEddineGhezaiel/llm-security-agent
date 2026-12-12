# Design decisions

One entry per decision, newest at the bottom. Format: date, decision, why, alternatives considered.

## 2026-12-11 · Step 0: project setup

### uv + `pyproject.toml` replace `requirements.txt` + pip
- **Why:** one file holds dependencies, ruff and pytest settings; `uv.lock` pins every transitive version for Docker and CI (steps 11+). uv was already installed. The old Streamlit Cloud demo deploys from the separate `llm-security-rag` repo, so deleting `requirements.txt` here does not affect it.
- **Linux PyTorch:** `[tool.uv.sources]` takes torch from the CPU-only index on Linux (Docker, CI): the default Linux wheel pulls GBs of CUDA libraries. Windows/macOS PyPI wheels are CPU-only already. `torch` is listed as a direct dependency only so this source applies.
- **Alternatives:** keep `requirements.txt` + pip (no lock file for transitive versions, ruff/pytest config would still need a `pyproject.toml`); Poetry (slower, and uv was already installed).

### Python 3.13
- **Why:** installed on the dev machine and the version the original RAG project was tested on. `requires-python = ">=3.13,<3.14"` keeps the lock file to one Python version.
- **Alternatives:** 3.11+ as written in CLAUDE.md: wider range, but more combinations to resolve and nothing gained.

### Settings live in two places
- **`src/core/config.py`** (pydantic-settings, reads `.env` / environment): what changes per environment: API keys (as `SecretStr`, hidden in logs), model names, Langfuse connection. Keys are optional so tests and `src.ingest` run without them; the call that needs a key reports it missing.
- **`src/config.py`** (plain constants): the RAG tuning values (chunk sizes, thresholds, switches). They were measured on the eval set and carry the reason for each value; they are not deployment settings. The eval flips some of them at runtime.
- Step 1 moves `src/config.py` into `src/rag/` and points the RAG's Groq key and model names at `src/core/config.py`.
- **Langfuse:** `LANGFUSE_BASE_URL` (the current docs' name), not `LANGFUSE_HOST` (deprecated).
- **Alternatives:** move everything into pydantic-settings (makes measured constants look tunable per environment, and the eval's runtime flips harder); keep `os.environ` + dotenv as the old code does (no validation, no secret masking).

### Folder layout: each step creates its own folder
- Target layout (from CLAUDE.md), confirmed: `src/{rag,data,mcp_server,agents,core,api,ui}`, `evals/`, `redteam/`, `docs/`, `tests/`.
- **Why:** git does not keep empty folders, so creating them now would mean placeholder files nobody reads. Step 0 creates only `src/core/` and `docs/`.
- **Alternatives:** create every folder now with `.gitkeep` / empty `__init__.py`.

### Old RAG UI and eval kept unchanged for now
- `app.py` (Streamlit over the RAG pipeline) and `eval/` (retrieval ablation + golden set) keep working as they are. Step 8 replaces the UI with `src/ui/` over the API; step 10 decides whether `eval/` merges into `evals/`.
- **Why:** they still work, the eval is the baseline for step 1's before/after check, and rewriting them now would be throwaway work.

### Ruff: default rules, line length 120, no reformat of existing code
- Ruff 0.17's default rule set is wide (bugbear, pyupgrade, implicit string concatenation, blind `except`...). It stays on for new code.
- Existing code: only `lru_cache(maxsize=None)` → `functools.cache` in `src/` (same function, applied by ruff). `app.py` and `eval/run_eval.py` get per-file ignores for their intentional patterns instead of edits (previous decision).
- `ruff format` is not run on existing code: it would churn the retrieval code for no behavior change.
- **Why 120:** the existing code is written to ~120 columns.

## 2026-12-12 · Step 1: RAG module and tracing

### All six RAG modules move into `src/rag/`
- `config`, `ingest`, `retrieve`, `cache`, `generate`, `pipeline` moved with `git mv` (history kept), logic unchanged. `src/` now holds only packages (`rag/`, `core/`).
- **Why:** `generate.py` holds `rewrite_question` and `check_citations`, which steps 4 and 5 reuse: it belongs next to the retrieval it works with. The user chose this over moving retrieval only.
- **Alternatives:** move only `config` / `ingest` / `retrieve` and leave the rest loose in `src/` until a later step.

### `search(query, k)` returns parent chunks as a Pydantic `Chunk`
- `Chunk` = id, text, source, title, section, page_start, page_end, score. `score` is the cross-encoder probability that the refusal gate compares to `MIN_RERANK_SCORE` (cosine when `USE_RERANK` is off). Re-exported as `from src.rag import search, Chunk`.
- Returns **parents**: they are what the LLM reads and cites, and each carries its best child's score. `k` goes to a new `retrieve(..., max_parents)` parameter whose default is the old value; at most 8 (`TOP_K_CHILDREN`) since parents come from the 8 best children.
- `pipeline.ask` keeps calling `retrieve()`: the UI's diagnostics need every candidate child, which `search` hides.
- **Alternatives:** return children (too small to cite, and the gate works on parents); return plain dicts (CLAUDE.md asks for Pydantic tool I/O, and step 3's MCP tool needs a schema).

### Model names and the Groq key come from settings
- `LLM_MODEL` / `REWRITE_MODEL` left `src/rag/config.py`; generation reads `settings.llm_model` / `settings.fast_model`, whose defaults are the same strings. `tests/test_core_config.py` pins those defaults and checks both Groq calls use them (user request: generation must not change silently). The eval still writes the same `LLM_MODEL` / `REWRITE_MODEL` keys in its results.
- `env_key()` reads `settings.groq_api_key`. `python-dotenv` dropped as a direct dependency: pydantic-settings reads `.env` and still installs it.

### Before/after test: a recorded baseline, order checked for answerable questions only
- `tests/record_retrieval_baseline.py` ran on the pre-move code (commit `795bdda`), final configuration, all 34 golden questions (26 answerable, 8 unanswerable). `tests/test_rag_regression.py` checks that `search(q, 4)` returns the same parents with the same metadata and scores within `rel=1e-4`, and the same order for answerable questions. It skips without an index (CI) and, with a message, once the corpus version changes (step 9 adds a poisoned document): re-record then.
- **Why not order for unanswerable questions:** recording twice on the same code, u04 ("Will it rain in Paris this weekend?") came back with its 3rd and 4th parents swapped (once in about 10 runs). Its candidates tie exactly in RRF (1/62 vs 1/62) and score ~1e-5; the vector and BM25 inputs looked stable in isolation, so the root cause is not pinned down. Unanswerable questions are refused on their best score, so their order never reaches the LLM. Same family as step 0's q27 note.
- Runs in the default `pytest` (about 40 s on a normal machine; several minutes when the CPU is slow).
- **Alternatives:** a one-off comparison script (no guard for steps 3-9 that wrap `search`); order-insensitive for every question (would miss a change in citation numbering).

### Langfuse tracing: SDK v5, our own client from settings, a silent no-op without keys
- `langfuse==5.3.0` (latest, OpenTelemetry-based, `@observe`). `src/core/tracing.py` builds the client from `Settings`: the SDK only reads environment variables, our keys live in `.env`. Code imports `observe` / `langfuse` from there, so the client is registered before the first traced call.
- **On** only when both keys are set and `LANGFUSE_TRACING_ENABLED` is not `false`. **Off** registers a client with placeholder keys and `tracing_enabled=False`. Read in the SDK source: left without keys, it logs an "Authentication error" warning at start-up and again on every traced call. The user asked for tracing to turn itself off without keys, with no network calls and no errors. `tests/test_tracing.py` runs a fresh process with sockets blocked and asserts no output at all; it fails if the off path gives the SDK no keys. `tests/conftest.py` turns tracing off for the whole suite, so tests never send traces even with real keys in `.env`.
- **Traced:** `ask` is the root (input: question + history; output: answer, sources, refused, cached, top score, usage). `retrieve` is a retriever span whose output is parent ids + scores, not the ~30 candidate texts. Every Groq call goes through `generate._chat`, a generation with model, parameters, messages, output and token usage. `capture_input=False` wherever `api_key` is an argument: a visitor's Groq key never reaches Langfuse. `ask` returns `trace_id`; the CLI prints the trace link.
- Langfuse Cloud receives the questions, the retrieved passages (from public documents) and the answers.
- Old eval: run it with `LANGFUSE_TRACING_ENABLED=false`; `--no-llm` calls `retrieve` ~170 times, one trace each.
- **Alternatives:** helpers only, nothing real traced until step 4 (the user chose instrumenting now); Langfuse's OpenAI drop-in (the Groq client is not OpenAI's); a LangChain callback handler (no LangChain yet: step 4 decides).

## 2026-12-12 · Step 2: structured data source (SQL)

### The SQL data is OWASP's framework mappings plus real incidents; no `attack_techniques` table
- **Tables:** `owasp_llm_risks` (10 rows, a lookup table), `framework_mappings` (331 rows: Appendix A of the OWASP 2026 PDF, each risk mapped to 9 external frameworks such as MITRE ATLAS, CWE and NIST AI 600-1, primary or supporting, with OWASP's one-line reason and the page) and `incidents` (21 real cases with a checked source). Schema and column comments: `src/data/schema.sql`.
- **Why:** the SQL source must answer what the RAG can't: reverse lookups ("which risks map to ATLAS Exfiltration?"), counts, filters by year or framework. Appendix A was left out of the RAG index on purpose (as text it was retrieval noise), so the two sources don't overlap. Incidents bring dated, real-world facts the corpus doesn't have.
- **Alternatives:** CLAUDE.md's example `attack_techniques` (name, category, risk, example, defenses): dropped (user decision) because it would mostly restate the prompt-injection cheat sheet already in the RAG, written by us rather than taken from a source. The incidents' fixed `technique` list covers the "by technique" questions. A `frameworks` table (code, name, version): the 9 codes and versions are in the schema comments instead.

### One main risk per incident
- `incidents.risk_id` is one OWASP 2026 risk, our classification. Simpler SQL for the LLM (no join table), at the cost of losing secondary risks: EchoLeak also touches LLM02 and LLM10, the Bard markdown-image exfiltration is filed under LLM10 but starts with an LLM01 injection. User decision.
- **Alternative:** an `incident_risks` link table (many-to-many): complete, but every "incidents for risk X" query needs a join the LLM can get wrong.
- **Rule (2026-12-13, user decision): exfiltration through rendered output is LLM10.** When injected instructions make the AI render a link or image whose URL sends data to the attacker, the main risk is LLM10 Improper Output Handling, not LLM01. Sources in the corpus: LLM10's Common Example #7 (page 56) describes exactly this (the chat UI renders Markdown images or link previews from model output, and data leaves through the URL), and LLM01's note (page 11) says sanitizing model output before it reaches downstream components belongs to LLM10. Applied to Bard (row 8, already LLM10) and Slack AI (row 18, moved from LLM01). Slack's link needed a click rather than auto-rendering, but the pattern is the same: model output that isn't checked carries data to an attacker's URL. EchoLeak (row 19) stays LLM01: its checked source (the CVE record) does not describe the channel the data leaves through.

### Seed CSVs are the source of truth; the database is built from them
- `src/data/seed/*.csv` are committed and reviewed in git diffs; `python -m src.data.seed` rebuilds `storage/security.db` (git-ignored, like the index) with foreign keys on, into a temporary file swapped in at the end. Nothing reads the PDF at runtime (user request).
- `framework_mappings.csv` comes from a one-off script, `python -m src.data.extract_mappings`: PyMuPDF's `find_tables()` gives the cell boxes and the text is read inside each box (the table extractor's own text drops the spaces between words). Rows split by a page break are joined.
- `tests/test_seed_data.py` checks the CSV against the PDF from the page text, separately from the table extraction: (1) the coverage matrix: ● means at least one primary row, ○ supporting rows only, — no rows; (2) the ●/○ marks counted per risk, per framework and per level must equal the CSV's row counts. The matrix alone can't see a row dropped inside a cell; the counts can (checked by deleting, moving and relabelling rows). The PDF's matrix and sections agree everywhere: no exceptions needed.
- **Alternatives:** parse the PDF in the seed script (a PyMuPDF update could silently change the data, and the diff is not reviewable); JSON seed files (CSV opens in a spreadsheet and diffs line by line).

### Incidents: every source fetched and checked; none dropped
- Each row's source was fetched and its summary compared with the page; summaries say only what the source says. All 21 candidates were kept.
- **Source replaced** after the first one failed (403, a redirect to another host, or a page that needs JavaScript): Mata v. Avianca (the court's opinion on CourtListener), Replit (Gizmodo), Slack AI (PromptArmor's own write-up), Air Canada (CBS News), DPD (TechRadar), Samsung (TechRadar), Bing "Sydney" (Simon Willison's post), Vanna.AI (JFrog's write-up, plus the CVE record), EchoLeak (the CVE record, read through the CVE API because the NVD and cve.org pages need JavaScript; the row links the cve.org page).
- **Claims cut** because the source did not support them: Amazon Q (the AWS bulletin says malicious code was committed through an over-scoped token and failed to run; it does not say it was a prompt to delete files), Bing "Sydney" (no name of the user or the exact prompt), EchoLeak (the CVE record does not name the finder or the zero-click email vector), Chevrolet (does not say whether the dealer refused the deal), Samsung (the later staff-wide ban is not in that article), DPD (no source line that DPD disabled the bot), the ChatGPT extraction paper (its abstract describes a "divergence attack", not the repeat-a-word prompt).

### Read-only SQL: enforced by SQLite, not by parsing the query
- `src/data/query.py` `run_query(sql, max_rows=50) -> QueryResult` (status, columns, rows, row_count, truncated, message). The SQL comes from an LLM, so it is untrusted (prompt injection could steer it).
- **Layers:** the file is opened with `mode=ro`; an authorizer allows only SELECT / READ / FUNCTION / RECURSIVE and denies everything else; `execute()` rejects a second statement; `fetchmany(max_rows + 1)` gives the row limit (cap 200) and the `truncated` flag without rewriting the SQL; a progress handler stops a query after 2 s; `SQLITE_LIMIT_LENGTH` caps any string or blob at 1 MB. Errors return SQLite's one-line message (e.g. `no such column: severity`) so the LLM can fix its query; never a traceback.
- **Found while testing:** `VACUUM INTO 'copy.db'` works on a `mode=ro` connection: it writes a full copy of the database to a new file. Its first authorizer action is ATTACH, so the allow-list blocks it; a deny-list or `mode=ro` alone would not. `tests/test_query.py` runs 23 forbidden statements and checks that each fails, the row counts don't change and no file is written.
- **Alternatives:** a keyword or regex filter, or `sqlparse` (bypassed with comments, case or `WITH ... DELETE`; the engine knows what each statement really does); `mode=ro` only (misses `VACUUM INTO`, and gives no time or size limit); `PRAGMA query_only` (same gap, and the query could turn it off without the authorizer).
- **Limits:** 50 rows by default covers any filtered list over this data and keeps the LLM's context small; every query here takes milliseconds, so 2 s only stops runaway ones (endless recursive CTEs, huge cross joins).

### Slow tests are skipped by default
- `tests/test_rag_regression.py` is marked `slow` and `pyproject.toml` sets `addopts = "-m 'not slow'"`: `uv run pytest` runs the fast tests (~12 s), `uv run pytest -m slow` only the regression test (needs the index and the models). Run both at the end of a step. `--durations` showed no other test above 2.5 s.

### Licensing
- `framework_mappings.csv` holds OWASP's text (the element names and the one-line `relevance` reasons), an adapted extract of a CC BY-SA 4.0 document. `data/raw/SOURCES.md` credits it. Incident summaries are our own words; each row links its source.
