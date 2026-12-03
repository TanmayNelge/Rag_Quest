import sys
import types

import pytest

from tools._llm import LLMError, OpenAICompatLLM, call_llm


@pytest.fixture
def stub_openai(monkeypatch):
    """Replace the `openai` package with a stub that records how it is configured."""
    calls = {}

    class Completions:
        def create(self, **kwargs):
            calls["request"] = kwargs
            message = types.SimpleNamespace(content="SELECT 1")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    class OpenAI:
        def __init__(self, api_key, base_url):
            calls["api_key"], calls["base_url"] = api_key, base_url
            self.chat = types.SimpleNamespace(completions=Completions())

    module = types.ModuleType("openai")
    module.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", module)
    for var in ("LLM_PROVIDER", "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(var, raising=False)
    return calls


def test_gemini_is_the_default_provider(stub_openai, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    llm = OpenAICompatLLM()
    assert llm.provider == "gemini"
    assert stub_openai["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert llm.complete("sys", "hi") == "SELECT 1"
    assert stub_openai["request"]["messages"][0] == {"role": "system", "content": "sys"}
    assert "temperature" not in stub_openai["request"]


def test_groq_provider_and_model_override(stub_openai, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "q-key")
    monkeypatch.setenv("GROQ_MODEL", "my-model")
    llm = OpenAICompatLLM()
    llm.complete("s", "p")
    assert stub_openai["base_url"] == "https://api.groq.com/openai/v1"
    assert stub_openai["request"]["model"] == "my-model"
    assert stub_openai["request"]["temperature"] == 0


def test_missing_key_gives_a_helpful_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        OpenAICompatLLM()


def test_unknown_provider_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(LLMError, match="Unknown LLM_PROVIDER"):
        OpenAICompatLLM()


def test_api_failure_is_wrapped_with_model_hint(stub_openai, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    llm = OpenAICompatLLM()

    def boom(**kwargs):
        raise RuntimeError("404 model not found")

    llm._client.chat.completions.create = boom
    with pytest.raises(LLMError, match="GEMINI_MODEL"):
        llm.complete("s", "p")


def test_call_llm_accepts_objects_and_plain_functions():
    class Obj:
        def complete(self, system, prompt):
            return f"obj:{prompt}"

    assert call_llm(Obj(), "s", "x") == "obj:x"
    assert call_llm(lambda s, p: f"fn:{p}", "s", "x") == "fn:x"
