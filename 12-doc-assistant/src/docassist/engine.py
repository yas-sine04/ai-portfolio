"""Moteur de l'assistant : récupération (meilleure configuration du projet 08) + génération citée
(prompt du projet 07), en réponse complète ou en flux (streaming)."""
from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

from rag.pipeline import extract_citations, is_refusal
from rag.prompts import SYSTEM_PROMPT, USER_TEMPLATE, format_context

from .config import MAX_TOKENS, PRICE_IN, PRICE_OUT, TOP_K


@dataclass
class Source:
    n: int
    title: str
    url: str
    excerpt: str
    score: float

    def to_dict(self) -> dict:
        return {"n": self.n, "title": self.title, "url": self.url, "excerpt": self.excerpt,
                "score": round(self.score, 4)}


def cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * PRICE_IN + completion_tokens * PRICE_OUT) / 1e6


class Engine:
    def __init__(self, retriever, llm, k: int = TOP_K, max_tokens: int = MAX_TOKENS, spec: str = ""):
        self.retriever, self.llm, self.k, self.max_tokens, self.spec = retriever, llm, k, max_tokens, spec

    def _retrieve(self, question: str) -> tuple[list[Source], list[dict], float]:
        t = time.perf_counter()
        hits = self.retriever.retrieve(question, self.k)
        sources = [Source(i, c.title, c.url, c.text, s) for i, (c, s) in enumerate(hits, start=1)]
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(
                        context=format_context([(s.title, s.excerpt) for s in sources]), question=question)}]
        return sources, messages, 1000 * (time.perf_counter() - t)

    @staticmethod
    def _finish(text: str, sources: list[Source]) -> dict:
        refused = is_refusal(text)
        cited = [] if refused else extract_citations(text, len(sources))
        return {"answer": text, "refused": refused, "cited": cited,
                "sources": [s.to_dict() for s in sources]}

    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()
        sources, messages, retrieval_ms = self._retrieve(question)
        resp = self.llm.chat(messages, max_tokens=self.max_tokens)
        out = self._finish(resp.text, sources)
        out["usage"] = {"prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
                        "cost_eur": cost(resp.prompt_tokens, resp.completion_tokens),
                        "retrieval_ms": round(retrieval_ms, 1),
                        "total_ms": round(1000 * (time.perf_counter() - t0), 1)}
        return out

    def stream(self, question: str) -> Iterator[tuple[str, dict]]:
        """Événements : ("sources", …) puis ("token", {"text": …}) répétés, puis ("done", …)."""
        t0 = time.perf_counter()
        sources, messages, retrieval_ms = self._retrieve(question)
        yield "sources", {"sources": [s.to_dict() for s in sources]}
        parts: list[str] = []
        for piece in self.llm.stream(messages, max_tokens=self.max_tokens):
            parts.append(piece)
            yield "token", {"text": piece}
        text = "".join(parts).strip()
        out = self._finish(text, sources)
        # le flux OpenAI ne renvoie pas toujours l'usage : estimation à ~4 caractères par token
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        completion_tokens = max(1, len(text) // 4)
        out["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                        "estimated": True, "cost_eur": cost(prompt_tokens, completion_tokens),
                        "retrieval_ms": round(retrieval_ms, 1),
                        "total_ms": round(1000 * (time.perf_counter() - t0), 1)}
        yield "done", out
