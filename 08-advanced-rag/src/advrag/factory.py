"""Construit un récupérateur à partir d'une spécification « découpage | récupérateur », par exemple
« by_heading | hybrid+bge-reranker-m3 », et l'adapte à l'interface du pipeline du projet 07.
Utilisé par l'évaluation (projet 09) et l'assistant documentaire (projet 12)."""
from __future__ import annotations

from rag.chunking import Chunk

from .chunkers import Span, chunk_corpus
from .config import RERANK_CANDIDATES, RERANKERS
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever


class SpanRetrieverAdapter:
    """Expose un récupérateur avec l'interface `retrieve(question, k)` de RAGPipeline (projet 07) et
    mémorise les passages récupérés (positions comprises) pour les métriques de contexte."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.last: list[Span] = []

    def retrieve(self, question: str, k: int) -> list[tuple[Chunk, float]]:
        hits = self.retriever.search(question, k)
        self.last = [self.retriever.spans[i] for i, _ in hits]
        return [(Chunk(s.chunk_id, s.doc_id, s.title, s.url, s.text, rank, {"start": s.start, "end": s.end}), score)
                for rank, (s, (_, score)) in enumerate(zip(self.last, hits))]


def parse_spec(spec: str) -> tuple[str, str]:
    chunking, retriever = (p.strip() for p in spec.split("|"))
    return chunking, retriever


def build_retriever(spec: str, docs, embedder, spans: list[Span] | None = None, cache: bool = True):
    chunking, name = parse_spec(spec)
    spans = spans if spans is not None else chunk_corpus(docs, chunking)
    if name == "bm25":
        return BM25Retriever(spans)
    dense = DenseRetriever(spans, embedder, cache_key=chunking if cache else None)
    if name == "dense":
        return dense
    hybrid = HybridRetriever(BM25Retriever(spans), dense)
    if name == "hybrid_rrf":
        return hybrid
    if name.startswith("hybrid+") and name[7:] in RERANKERS:
        return RerankRetriever(hybrid, RERANKERS[name[7:]], RERANK_CANDIDATES, label=name)
    raise ValueError(f"récupérateur inconnu : {name}")
