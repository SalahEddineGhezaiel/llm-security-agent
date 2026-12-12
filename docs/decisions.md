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
