"""Settings that change per environment (keys, model names), read from .env or environment variables.

The RAG tuning constants stay in src/config.py: they are measured values, not deployment settings (docs/decisions.md).
"""
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
# save_report's limits, shared by the MCP server and the human's edit (Approval), so an edit that fits is never refused
MAX_REPORT_TITLE = 200
MAX_REPORT_CHARS = 100_000  # a long report is ~20k characters; this only stops a runaway or injected payload


class Settings(BaseSettings):
    # env_ignore_empty: a blank "KEY=" line copied from .env.example counts as unset, not as ""
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_ignore_empty=True, extra="ignore")

    # Optional so tests and ingest run without keys; the Groq / Langfuse call is where a missing key is reported.
    groq_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-120b"  # generation: the strongest general chat model on Groq
    fast_model: str = "openai/gpt-oss-20b"  # routing, grading, rewriting: easy tasks, cheaper and faster
    tavily_api_key: SecretStr | None = None  # web_search (step 8); without it that one tool reports an error

    # The comparison's judge (evals/gemini_judge.py, step 11b): another provider, so the system's model never grades itself
    gemini_api_key: SecretStr | None = None
    judge_model: str = "gemini-3.5-flash-lite"

    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"  # EU cloud; LANGFUSE_HOST is the deprecated name
    langfuse_tracing_enabled: bool = True  # LANGFUSE_TRACING_ENABLED=false: off even with keys (tests, eval runs)

    # MCP server (src/mcp_server). Loopback only: the server has no authentication (docs/decisions.md).
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001  # 8000 stays free for the FastAPI app (step 8)


settings = Settings()
