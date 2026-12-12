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
