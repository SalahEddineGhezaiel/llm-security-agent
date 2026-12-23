import asyncio
from types import SimpleNamespace

import groq
import httpx

from src.core import llm
from src.core.config import Settings
from src.rag import generate as generate_mod
from src.rag.config import LLM_TEMPERATURE
from tests.fake_groq import FakeGroq


def test_model_defaults_are_the_pre_step1_rag_models(monkeypatch):
    # step 1 moved LLM_MODEL / REWRITE_MODEL from src/config.py into settings: generation must not change silently
    for var in ("LLM_MODEL", "FAST_MODEL"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.llm_model == "openai/gpt-oss-120b"
    assert s.fast_model == "openai/gpt-oss-20b"


def test_groq_calls_use_the_settings_models(monkeypatch):
    calls = []

    def create(**kwargs):
        calls.append(kwargs["model"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                               usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1))

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(generate_mod, "_client", lambda api_key=None: fake)
    monkeypatch.setattr(generate_mod, "settings", SimpleNamespace(llm_model="big", fast_model="small"))
    generate_mod.generate([])
    generate_mod.rewrite_question("and it?", [{"question": "q", "answer": "a"}])
    assert calls == ["big", "small"]


def test_classic_rag_and_the_agents_answer_with_the_same_settings(monkeypatch):
    """Step 11b compares them: the real request bodies, as Groq receives them."""
    settings = Settings(_env_file=None, groq_api_key="test")
    monkeypatch.setattr(llm, "settings", settings)
    fake = FakeGroq()
    fake.install(monkeypatch.setattr)
    client = groq.Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(fake.answer)))
    monkeypatch.setattr(generate_mod, "_client", lambda api_key=None: client)
    generate_mod.generate([{"role": "user", "content": "q"}])
    asyncio.run(llm.chat_model(settings.llm_model, LLM_TEMPERATURE).ainvoke("q"))  # as research.run and supervisor.run
    classic, agents = [{k: v for k, v in b.items() if k != "messages"} for b in fake.bodies]
    for name in ("model", "temperature", "reasoning_effort"):
        assert classic[name] == agents[name]
    # what only LangChain sends: Groq's own defaults
    assert {k: v for k, v in agents.items() if k not in classic} == {
        "n": 1, "stop": None, "stream": False, "service_tier": "on_demand", "reasoning_format": None}
