import os

# Runs before any src import: tests never send traces, even with real Langfuse keys in .env. Settings and the Langfuse
# SDK both read this variable. tests/test_tracing.py covers the missing-keys path on its own.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
