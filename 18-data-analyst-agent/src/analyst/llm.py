"""Client minimal /chat/completions (llama.cpp, vLLM, Ollama ou fournisseur hébergé : seule l'URL change)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    finish_reason: str = ""


class LLM:
    def __init__(self, base_url: str = LLM_BASE_URL, model: str = LLM_MODEL, api_key: str = LLM_API_KEY,
                 timeout: float = 900.0):
        self.base_url, self.model = base_url.rstrip("/"), model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        local = urlparse(self.base_url).hostname in ("127.0.0.1", "localhost")
        self.http = httpx.Client(timeout=timeout, headers=headers, trust_env=not local)

    def chat(self, messages: list[dict], max_tokens: int = 800, temperature: float = 0.0,
             retries: int = 2) -> Completion:
        # cache_prompt : llama.cpp réutilise le préfixe commun (le schéma) d'une requête à l'autre.
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "cache_prompt": True}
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
        ch = d["choices"][0]
        u = d.get("usage", {})
        return Completion(ch["message"].get("content") or "", u.get("prompt_tokens", 0),
                          u.get("completion_tokens", 0), time.perf_counter() - t0, ch.get("finish_reason", ""))
