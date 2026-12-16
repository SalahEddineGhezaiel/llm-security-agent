import os
import subprocess
import sys

from src.core.config import ROOT, Settings
from src.core.tracing import tracing_enabled

# A fresh process, so the client registration at import and the SDK's flush at exit are covered too. The settings are
# swapped for key-less ones before src.core.tracing is imported (the real ones would read the keys in .env).
NO_KEYS_RUN = """
import socket

def no_network(*args, **kwargs):
    raise AssertionError("network call while tracing is off")

socket.socket.connect = socket.create_connection = no_network

import src.core.config as core_config
core_config.settings = core_config.Settings(_env_file=None)
from src.core.tracing import langfuse, observe

@observe(as_type="generation")
def call(x):
    langfuse.update_current_generation(model="m", usage_details={"input": 1, "output": 1})
    return x + 1

assert call(1) == 2
langfuse.flush()
print("ok")
"""


def test_tracing_needs_both_keys_and_the_switch():
    keys = {"langfuse_public_key": "pk", "langfuse_secret_key": "sk"}
    assert tracing_enabled(Settings(_env_file=None, **keys, langfuse_tracing_enabled=True))  # conftest set it false
    assert not tracing_enabled(Settings(_env_file=None, **keys, langfuse_tracing_enabled=False))
    assert not tracing_enabled(Settings(_env_file=None, langfuse_public_key="pk"))


def test_without_keys_tracing_is_off_offline_and_silent():
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGFUSE_")}  # conftest's switch removed too
    proc = subprocess.run([sys.executable, "-c", NO_KEYS_RUN], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
    assert proc.stderr == ""  # any SDK warning or error at import, call or exit would land here


# A whole agent run with tracing on, in a fresh process (one Langfuse client per process). The spans stay in memory.
TRACED_RUN = """
import asyncio
from functools import partial

import langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import src.core.config as core_config
from tests.fake_groq import DAILY, FakeGroq

core_config.settings = core_config.Settings(
    _env_file=None, groq_api_key="GROQ-SECRET", langfuse_public_key="pk", langfuse_secret_key="LF-SECRET",
    langfuse_base_url="http://127.0.0.1:9")
exporter = InMemorySpanExporter()
langfuse.Langfuse = partial(langfuse.Langfuse, span_exporter=exporter)

from src.agents import research
from src.mcp_server import server
from src.rag import Chunk

FakeGroq(fast=DAILY).install(setattr)
server.search = lambda query, k=4: [Chunk(id="p1", text="t", source="a.pdf", title="A", section="s", page_start=1,
                                          page_end=1, score=0.9)]
state = asyncio.run(research.run("How to stop injection?", server=server.mcp))
research.langfuse.flush()

spans = [s for s in exporter.get_finished_spans()
         if f"{s.context.trace_id:032x}" == state["trace_id"]]
names = {s.context.span_id: s.name for s in spans}
parents = [(s.name, names.get(s.parent.span_id) if s.parent else None) for s in spans]
assert ("research", None) in parents and ("LangGraph", "research") in parents, parents
assert ("search_documents", "research") in parents, parents  # our tool span, once
assert [n for n, _ in parents].count("search_documents") == 1, parents
assert ("tools/call search_documents", "search_documents") in parents, parents  # the MCP server's span, linked
everything = " ".join(s.to_json() for s in exporter.get_finished_spans())
assert "Rate limit for openai/gpt-oss-20b" in everything  # the switch can be seen in the trace
assert "SECRET" not in everything
print("ok")
"""


def test_a_run_is_one_trace_linked_to_the_mcp_server():
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGFUSE_")}
    proc = subprocess.run([sys.executable, "-c", TRACED_RUN], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
