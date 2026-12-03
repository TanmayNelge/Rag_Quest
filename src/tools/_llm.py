"""Tiny LLM helper for the structured tools (text-to-SQL and question -> log filters).

Uses the same settings as .env.example:
    LLM_PROVIDER   "gemini" (default) or "groq"
    GEMINI_API_KEY / GROQ_API_KEY
    GEMINI_MODEL / GROQ_MODEL   optional model overrides
Both providers speak the OpenAI API, so the `openai` package from requirements.txt is enough.

If the agent has its own LLM client, just pass it to the tools instead: anything
with `.complete(system, prompt) -> str`, or a plain function `(system, prompt) -> str`, works.
"""

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402,F401  (importing it runs load_dotenv(), so .env keys are available)

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        # Google renames Flash models often - override GEMINI_MODEL in .env if this one is rejected.
        "default_model": "gemini-3.8-flash",
        "temperature": None,   # keep the provider default (Gemini 3 models prefer it)
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "default_model": "openai/gpt-oss-20b",
        "temperature": 0,
    },
}


class LLMError(RuntimeError):
    """The LLM is not configured or the call failed."""


class OpenAICompatLLM:
    def __init__(self, provider: str | None = None, model: str | None = None):
        name = (provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
        if name not in PROVIDERS:
            raise LLMError(f"Unknown LLM_PROVIDER '{name}' (use one of: {', '.join(PROVIDERS)}).")
        spec = PROVIDERS[name]
        key = os.getenv(spec["key_env"])
        if not key:
            raise LLMError(f"{spec['key_env']} is not set - copy .env.example to .env and fill it in.")

        from openai import OpenAI  # imported lazily so tests don't need network or the package

        self.provider = name
        self.model = model or os.getenv(spec["model_env"]) or spec["default_model"]
        self._model_env = spec["model_env"]
        self._temperature = spec["temperature"]
        self._client = OpenAI(api_key=key, base_url=spec["base_url"])

    def complete(self, system: str, prompt: str) -> str:
        kwargs = {} if self._temperature is None else {"temperature": self._temperature}
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                **kwargs,
            )
        except Exception as exc:  # network, quota, bad model name ...
            raise LLMError(
                f"{self.provider} call failed (model {self.model}): {exc}. "
                f"If the model name is the problem, set {self._model_env} in .env."
            ) from exc
        return response.choices[0].message.content or ""


def get_default_llm() -> OpenAICompatLLM:
    return OpenAICompatLLM()


def call_llm(llm, system: str, prompt: str) -> str:
    """Call either an object with .complete(system, prompt) or a plain callable."""
    if hasattr(llm, "complete"):
        return llm.complete(system, prompt)
    return llm(system, prompt)
