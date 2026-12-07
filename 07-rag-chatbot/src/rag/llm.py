"""Couche d'abstraction LLM : tout serveur compatible avec l'API Chat Completions d'OpenAI.

Changer de fournisseur = changer 3 variables d'environnement (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY) :
llama.cpp local (défaut), OpenAI, Mistral, vLLM, Ollama...
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Iterator, Protocol

import httpx

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    extra: dict = field(default_factory=dict)


class LLM(Protocol):
    model: str

    def chat(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0) -> LLMResponse: ...


class OpenAICompatibleLLM:
    def __init__(self, base_url: str = LLM_BASE_URL, model: str = LLM_MODEL, api_key: str = LLM_API_KEY,
                 timeout: float = 300.0, transport: httpx.BaseTransport | None = None):
        self.model = model
        # trust_env=False : le serveur local ne doit pas passer par un éventuel proxy HTTP
        local = "127.0.0.1" in base_url or "localhost" in base_url
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport,
                                   headers={"Authorization": f"Bearer {api_key}"}, trust_env=not local)

    def chat(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0,
             retries: int = 2, response_format: dict | None = None) -> LLMResponse:
        """`response_format` (facultatif) est transmis tel quel : {"type": "json_schema", ...} active le
        décodage contraint par grammaire sur llama.cpp, vLLM ou l'API OpenAI."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if response_format:
            body["response_format"] = response_format
        for attempt in range(retries + 1):
            t = time.perf_counter()
            try:
                r = self.client.post("/chat/completions", json=body)
                r.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                retryable = isinstance(exc, httpx.TransportError) or exc.response.status_code >= 500
                if attempt == retries or not retryable:
                    raise
                time.sleep(2 ** attempt)
        data = r.json()
        usage = data.get("usage", {})
        return LLMResponse(text=data["choices"][0]["message"]["content"].strip(),
                           prompt_tokens=usage.get("prompt_tokens", 0),
                           completion_tokens=usage.get("completion_tokens", 0),
                           latency_s=time.perf_counter() - t, model=data.get("model", self.model),
                           extra={"timings": data.get("timings", {})})

    def stream(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0) -> Iterator[str]:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": True}
        with self.client.stream("POST", "/chat/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: ") or line.endswith("[DONE]"):
                    continue
                delta = json.loads(line[6:])["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta

    def health(self) -> bool:
        try:
            return self.client.get("/models", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False


class FakeLLM:
    """LLM déterministe pour les tests : renvoie une réponse qui cite la première source."""
    model = "fake"

    def __init__(self, answer: str | None = None):
        self.answer = answer
        self.calls: list[list[dict]] = []

    def chat(self, messages, max_tokens=400, temperature=0.0, **kwargs) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(self.answer or "Selon la fiche, la réponse est oui [1].", 100, 10, 0.01, "fake")

    def stream(self, messages, max_tokens=400, temperature=0.0, **kwargs) -> Iterator[str]:
        self.calls.append(messages)
        text = self.answer or "Selon la fiche, la réponse est oui [1]."
        for i, word in enumerate(text.split(" ")):
            yield word if i == 0 else " " + word

    def health(self) -> bool:
        return True
