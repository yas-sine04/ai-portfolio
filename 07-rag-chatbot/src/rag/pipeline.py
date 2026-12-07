"""Pipeline RAG : récupération -> construction du contexte -> génération -> extraction des citations."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .chunking import Chunk
from .config import TOP_K
from .llm import LLM
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE, format_context

REFUSAL_MARKER = "je ne sais pas"


def is_refusal(text: str) -> bool:
    """Vrai si le modèle refuse, même après une réponse partielle (« … Je ne sais pas : … »).

    Une réponse qui hésite puis refuse est comptée comme un refus : mieux vaut sous-estimer
    le taux de réponse que compter comme « répondue » une question non résolue.
    """
    return REFUSAL_MARKER in text.lower()
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    number: int
    title: str
    url: str
    text: str
    score: float
    chunk_id: str


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source]
    cited: list[int]
    refused: bool
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)

    @property
    def cited_sources(self) -> list[Source]:
        return [s for s in self.sources if s.number in self.cited]

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.text, "refused": self.refused, "cited": self.cited,
                "sources": [s.__dict__ for s in self.sources], "timings": self.timings, "usage": self.usage}


def extract_citations(text: str, n_sources: int) -> list[int]:
    """Numéros cités, dédupliqués, dans l'ordre d'apparition ; les numéros hors bornes sont ignorés."""
    seen = []
    for m in _CITATION.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    return seen


class DenseRetriever:
    def __init__(self, embedder, store):
        self.embedder, self.store = embedder, store

    def retrieve(self, question: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        return self.store.search(self.embedder.embed_query(question), k)


class RAGPipeline:
    def __init__(self, retriever, llm: LLM, k: int = TOP_K, max_tokens: int = 350):
        self.retriever, self.llm, self.k, self.max_tokens = retriever, llm, k, max_tokens

    def build_messages(self, question: str, hits: list[tuple[Chunk, float]]) -> list[dict]:
        context = format_context([(c.title, c.text) for c, _ in hits])
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)}]

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question vide")
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(question, self.k)
        t1 = time.perf_counter()
        resp = self.llm.chat(self.build_messages(question, hits), max_tokens=self.max_tokens)
        t2 = time.perf_counter()
        sources = [Source(i, c.title, c.url, c.text, round(s, 4), c.chunk_id)
                   for i, (c, s) in enumerate(hits, start=1)]
        refused = is_refusal(resp.text)
        return Answer(question, resp.text, sources, [] if refused else extract_citations(resp.text, len(sources)),
                      refused, timings={"retrieval_s": round(t1 - t0, 3), "generation_s": round(t2 - t1, 3),
                                        "total_s": round(t2 - t0, 3)},
                      usage={"prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens})
