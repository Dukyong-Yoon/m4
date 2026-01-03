# src/m4/llm/providers/gemini_proxy.py
"""
Gemini Proxy Provider (HTTP) — Vertex AI Notebook FastAPI bridge.

This client DOES NOT call the public Gemini API.
It only calls a user-managed HTTP endpoint (e.g., a FastAPI server running
inside Vertex AI Jupyter Notebook) that uses the Vertex AI SDK internally.

Expected server (recommended) endpoint:
  POST {GEMINI_PROXY_URL}{GEMINI_PROXY_PATH}   (default path: /chat)

Expected request JSON:
{
  "messages": [{"role":"system","content":"..."}, {"role":"user","content":"..."}],
  "temperature": 0.0,
  "max_tokens": 1024,
  "top_p": 0.95,
  "extra": {...}   // optional
}

Expected response JSON (supported):
{
  "text": "...",
  "raw_output": "...",        // optional
  "latency_sec": 0.123        // optional
}

Environment variables:
  - GEMINI_PROXY_URL          (required) e.g., http://<vertex-ip>:8081
  - GEMINI_PROXY_PATH         (optional) default: /chat
  - GEMINI_PROXY_TIMEOUT_S    (optional) default: 60
  - GEMINI_PROXY_API_KEY      (optional) if your proxy requires auth
  - GEMINI_PROXY_HEADER_KEY   (optional) default: Authorization
  - GEMINI_PROXY_HEADER_PREFIX(optional) default: Bearer
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


@dataclass(frozen=True)
class GeminiProxyHttpConfig:
    base_url: str
    path: str = "/chat"
    timeout_s: int = 60
    api_key: Optional[str] = None
    header_key_name: str = "Authorization"
    header_key_prefix: str = "Bearer"


class GeminiProxyError(RuntimeError):
    """Raised when the Gemini proxy call fails or returns an unexpected payload."""


class GeminiProxyClient:
    """HTTP client for a Gemini proxy running in a controlled environment (e.g., Vertex AI)."""

    def __init__(self, config: GeminiProxyHttpConfig):
        if not config.base_url:
            raise ValueError("GeminiProxyClient requires a non-empty base_url")
        self._cfg = config

    @classmethod
    def from_env(cls) -> Optional["GeminiProxyClient"]:
        """Create a client from environment variables. Returns None if not configured."""
        base_url = (os.getenv("GEMINI_PROXY_URL") or "").strip()
        if not base_url:
            return None

        path = (os.getenv("GEMINI_PROXY_PATH") or "/chat").strip() or "/chat"
        if not path.startswith("/"):
            path = f"/{path}"

        timeout_s_str = (os.getenv("GEMINI_PROXY_TIMEOUT_S") or "60").strip() or "60"
        try:
            timeout_s = int(timeout_s_str)
        except Exception:
            timeout_s = 60

        api_key = os.getenv("GEMINI_PROXY_API_KEY")
        header_key_name = (os.getenv("GEMINI_PROXY_HEADER_KEY") or "Authorization").strip()
        header_key_prefix = (os.getenv("GEMINI_PROXY_HEADER_PREFIX") or "Bearer").strip()

        cfg = GeminiProxyHttpConfig(
            base_url=base_url.rstrip("/"),
            path=path,
            timeout_s=timeout_s,
            api_key=api_key,
            header_key_name=header_key_name,
            header_key_prefix=header_key_prefix,
        )
        return cls(cfg)

    def generate(
        self,
        *,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float = 0.95,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Call the proxy and return raw text.

        Args:
            messages: list of {role, content}
            temperature: decoding temperature
            max_tokens: max output tokens
            top_p: nucleus sampling
            extra: optional dict passed through to server as "extra"
        """
        url = f"{self._cfg.base_url}{self._cfg.path}"
        headers: Dict[str, str] = {"Content-Type": "application/json"}

        # Optional auth for the proxy (NOT a public Gemini API key)
        if self._cfg.api_key:
            if self._cfg.header_key_prefix:
                headers[self._cfg.header_key_name] = f"{self._cfg.header_key_prefix} {self._cfg.api_key}"
            else:
                headers[self._cfg.header_key_name] = self._cfg.api_key

        payload: Dict[str, Any] = {
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "top_p": float(top_p),
            "extra": extra,
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self._cfg.timeout_s)
        except Exception as e:
            raise GeminiProxyError(f"Failed to call Gemini proxy at {url}: {type(e).__name__}: {e}") from e

        if resp.status_code >= 400:
            snip = (resp.text or "")[:5000]
            raise GeminiProxyError(f"Gemini proxy HTTP {resp.status_code}: {snip}")

        # Prefer JSON response; fallback to plain text
        try:
            data = resp.json()
        except Exception:
            return (resp.text or "").strip()

        text = self._extract_text(data)
        if text is None:
            # last resort: return serialized payload for debugging
            try:
                return json.dumps(data, ensure_ascii=False)
            except Exception:
                raise GeminiProxyError("Proxy response did not contain extractable text.") from None

        return text.strip()

    def _extract_text(self, data: Any) -> Optional[str]:
        """
        Extract text across supported response formats.

        Supported:
          - {"text": "..."}
          - {"raw_output": "..."}  (fallback)
          - OpenAI-like: {"choices":[{"message":{"content":"..."}}]}
          - Gemini-like candidates parts
        """
        if data is None:
            return None

        if isinstance(data, str):
            return data

        if not isinstance(data, dict):
            return None

        for k in ("text", "raw_output", "content", "output_text", "message"):
            v = data.get(k)
            if isinstance(v, str) and v.strip():
                return v

        # OpenAI-like
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0]
            if isinstance(c0, dict):
                msg = c0.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                txt = c0.get("text")
                if isinstance(txt, str) and txt.strip():
                    return txt

        # Gemini-like: {"candidates":[{"content":{"parts":[{"text":"..."}]}}]}
        cands = data.get("candidates")
        if isinstance(cands, list) and cands:
            c0 = cands[0]
            if isinstance(c0, dict):
                content = c0.get("content")
                if isinstance(content, dict):
                    parts = content.get("parts")
                    if isinstance(parts, list) and parts:
                        p0 = parts[0]
                        if isinstance(p0, dict):
                            t = p0.get("text")
                            if isinstance(t, str) and t.strip():
                                return t

        return None
