# src/m4/utils/llm_adapter.py
from __future__ import annotations

from m4.llm.providers.gemini_proxy import GeminiProxyClient


class LLMAdapter:
    """
    Minimal adapter to provide llm.complete(prompt, temperature)
    on top of GeminiProxyClient.generate(...)
    """

    def __init__(self, gemini_client):
        self.client = gemini_client

    def complete(self, prompt: str, temperature: float = 0.0) -> str:
        # Convert prompt to messages format required by GeminiProxyClient
        messages = [{"role": "user", "content": prompt}]
        # Adjust these arguments to match your GeminiProxyClient.generate signature.
        # Common patterns: generate(prompt=..., temperature=...)
        return self.client.generate(
            messages=messages,
            temperature=temperature,
        )
