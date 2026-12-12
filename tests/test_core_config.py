from types import SimpleNamespace

from src.core.config import Settings
from src.rag import generate as generate_mod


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
