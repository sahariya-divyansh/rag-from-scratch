"""Client for any OpenAI-compatible chat completions endpoint.

Works with a local Ollama server out of the box, and with LM Studio, vLLM,
llama.cpp's server, Groq, Together, OpenRouter, OpenAI and anything else that
speaks POST /chat/completions.

Environment variables:
    LLM_BASE_URL   default http://localhost:11434/v1 (Ollama)
    LLM_MODEL      default llama3.2
    LLM_API_KEY    optional; sent as a Bearer token
"""

import os

from .http import post_json

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "llama3.2"


class ChatClient:
    def __init__(self, model=None, base_url=None, api_key=None, temperature=0.0, max_tokens=512, timeout=120):
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    @classmethod
    def from_env(cls):
        """A client if the environment configures one, otherwise None."""
        if os.getenv("LLM_BASE_URL") or os.getenv("LLM_MODEL"):
            return cls()
        return None

    def chat(self, messages: list[dict], **overrides) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": overrides.get("temperature", self.temperature),
            "max_tokens": overrides.get("max_tokens", self.max_tokens),
        }
        data = post_json(f"{self.base_url}/chat/completions", payload, self.api_key, self.timeout)
        return (data["choices"][0]["message"].get("content") or "").strip()

    def __repr__(self):
        return f"ChatClient(model={self.model!r}, base_url={self.base_url!r})"
