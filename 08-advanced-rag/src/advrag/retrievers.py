"""Récupérateurs : lexical (BM25), sémantique (embeddings), hybride (RRF) et reranking (cross-encoder)."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunkers import Span
from .config import CACHE_DIR, RRF_K

# Mots vides français les plus fréquents : ils n'apportent rien au score BM25
STOPWORDS = set("""au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me
même mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une
vos votre vous c d j l à m n s t y été est sont être avoir a ont cette cet celle celui ceux quel quelle quels
quelles comment combien peut peuvent doit doivent faut il-elle si plus""".split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents, sans mots vides ; racinisation légère (pluriels en -s/-x)."""
    toks = re.findall(r"[a-z0-9]+", normalize(text))
    out = []
    for t in toks:
        if t in STOPWORDS or len(t) < 2:
            continue
        if len(t) > 4 and t[-1] in "sx":
            t = t[:-1]
        out.append(t)
    return out


class BM25Retriever:
    name = "bm25"

    def __init__(self, spans: list[Span]):
        self.spans = spans
        self.bm25 = BM25Okapi([tokenize(f"{s.title} {s.text}") for s in spans])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        return sorted(((int(i), float(scores[i])) for i in top), key=lambda x: -x[1])


class DenseRetriever:
    name = "dense"

    def __init__(self, spans: list[Span], embedder, cache_key: str | None = None):
        self.spans, self.embedder = spans, embedder
        self.matrix = self._embed(cache_key)

    def _embed(self, cache_key: str | None) -> np.ndarray:
        texts = [f"{s.title}\n{s.text}" for s in self.spans]
        path = None
        if cache_key:
            h = hashlib.sha1(("|".join(s.chunk_id for s in self.spans) + self.embedder.model_name).encode()).hexdigest()[:10]
            path = Path(CACHE_DIR) / f"emb_{cache_key}_{h}.npy"
            if path.exists():
                return np.load(path)
        m = self.embedder.embed_passages(texts, show_progress=True).astype(np.float32)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, m)
        return m

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.matrix @ self.embedder.embed_query(query).astype(np.float32)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        return sorted(((int(i), float(scores[i])) for i in top), key=lambda x: -x[1])


def rrf(rankings: list[list[tuple[int, float]]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion : score(d) = Σ 1 / (k + rang). Ne dépend que des rangs, donc pas besoin
    de rendre comparables des scores BM25 (non bornés) et cosinus (dans [-1, 1])."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


class HybridRetriever:
    name = "hybrid_rrf"

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, depth: int = 50):
        self.bm25, self.dense, self.depth = bm25, dense, depth
        self.spans = dense.spans

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return rrf([self.bm25.search(query, self.depth), self.dense.search(query, self.depth)])[:k]


class RerankRetriever:
    """Récupère `candidates` passages avec un premier étage, puis les réordonne avec un cross-encoder
    qui lit la question et le passage ensemble (plus précis, mais trop lent pour tout le corpus)."""

    def __init__(self, first_stage, model_name: str | None = None, candidates: int = 20,
                 label: str | None = None, model=None):
        self.first, self.candidates, self.spans = first_stage, candidates, first_stage.spans
        if model is None:  # un modèle déjà chargé peut être partagé entre plusieurs récupérateurs
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(model_name, device="cpu", max_length=512)
        self.model = model
        self.name = label or f"{first_stage.name}+rerank"

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        cand = self.first.search(query, self.candidates)
        pairs = [(query, f"{self.spans[i].title}\n{self.spans[i].text}") for i, _ in cand]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        return [(cand[o][0], float(scores[o])) for o in order[:k]]
