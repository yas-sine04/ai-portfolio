"""Client minimal pour une API de chat compatible OpenAI, avec appel d'outils (function calling).

Fonctionne avec llama.cpp (serveur local), vLLM ou un fournisseur hébergé : seule l'URL change.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict] = field(default_factory=list)   # [{"id", "name", "arguments" (str JSON)}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    finish_reason: str = ""

    def as_message(self) -> dict:
        """Message assistant à réinjecter dans l'historique."""
        msg = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in self.tool_calls]
        return msg


class ChatClient:
    def __init__(self, base_url: str = LLM_BASE_URL, model: str = LLM_MODEL, api_key: str = LLM_API_KEY,
                 timeout: float = 600.0):
        self.base_url, self.model = base_url.rstrip("/"), model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        local = urlparse(self.base_url).hostname in ("127.0.0.1", "localhost")
        # Un serveur local ne doit pas passer par un éventuel proxy HTTP de la machine.
        self.http = httpx.Client(timeout=timeout, headers=headers, trust_env=not local)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
             max_tokens: int = 600, retries: int = 2) -> ChatResult:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
        t0 = time.perf_counter()
        for attempt in range(retries + 1):
            try:
                r = self.http.post(f"{self.base_url}/chat/completions", json=body)
                if r.status_code >= 500 and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            except httpx.TransportError:
                if attempt == retries:
                    raise
                time.sleep(2 * (attempt + 1))
        d = r.json()
        choice = d["choices"][0]
        msg = choice["message"]
        calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                  "arguments": c["function"].get("arguments") or "{}"}
                 for i, c in enumerate(msg.get("tool_calls") or [])]
        usage = d.get("usage", {})
        return ChatResult(msg.get("content") or "", calls, usage.get("prompt_tokens", 0),
                          usage.get("completion_tokens", 0), time.perf_counter() - t0,
                          choice.get("finish_reason", ""))
