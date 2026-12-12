"""Langfuse tracing. Import `observe` and `langfuse` from here, not from the SDK: importing this module first registers
a client built from .env (the SDK itself only reads environment variables, and @observe looks up that client).

Tracing is on only when both keys are set and LANGFUSE_TRACING_ENABLED is not false. Otherwise the registered client
is a silent no-op: no network calls, no warnings. The SDK warns on every traced call if it is left without keys, so it
always gets placeholder keys with tracing_enabled=False instead.

Check your keys:  uv run python -m src.core.tracing
"""
import sys

from langfuse import Langfuse, observe

from src.core.config import Settings, settings

__all__ = ["langfuse", "observe"]

OFF_KEY = "tracing-off"  # placeholder for the disabled client, never sent anywhere


def tracing_enabled(s: Settings) -> bool:
    return bool(s.langfuse_tracing_enabled and s.langfuse_public_key and s.langfuse_secret_key)


def make_client(s: Settings) -> Langfuse:
    if not tracing_enabled(s):
        return Langfuse(public_key=OFF_KEY, secret_key=OFF_KEY, tracing_enabled=False)
    return Langfuse(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key.get_secret_value(),
                    base_url=s.langfuse_base_url)


langfuse = make_client(settings)


if __name__ == "__main__":
    if not tracing_enabled(settings):
        sys.exit("Tracing is off: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env "
                 "(and remove LANGFUSE_TRACING_ENABLED=false).")
    try:
        ok = langfuse.auth_check()
    except Exception as e:  # noqa: BLE001 - the SDK raises various errors on bad keys or no network: report, don't crash
        sys.exit(f"Langfuse auth failed at {settings.langfuse_base_url}: {e}")
    print(f"Langfuse auth OK at {settings.langfuse_base_url}" if ok else "Langfuse auth failed: check your keys")
