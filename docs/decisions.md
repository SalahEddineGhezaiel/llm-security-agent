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
