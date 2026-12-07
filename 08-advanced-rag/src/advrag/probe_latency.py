"""Mesure la latence des deux rerankers sur les mêmes questions (premier étage hybride identique).

BGE-reranker-v2-m3 (568 M paramètres) est le meilleur reranker multilingue ouvert, mais sur CPU son
coût par requête (20 paires question/passage de 512 tokens max) est-il compatible avec un assistant
interactif ? Usage : python -m advrag.probe_latency --n 10
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from rag.corpus import load_documents
from rag.embeddings import get_embedder

from .chunkers import chunk_corpus
from .config import RERANK_CANDIDATES, RERANKERS, REPORTS_DIR
from .questions import load_questions
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever


def main(n: int = 10, chunking: str = "recursive") -> dict:
    spans = chunk_corpus(load_documents(), chunking)
    hybrid = HybridRetriever(BM25Retriever(spans), DenseRetriever(spans, get_embedder(), cache_key=chunking))
    questions = [q["question"] for q in load_questions()[:n]]
    out = {"n_questions": n, "chunking": chunking, "candidates": RERANK_CANDIDATES}
    for name, path in RERANKERS.items():
        r = RerankRetriever(hybrid, path, RERANK_CANDIDATES, label=name)
        r.search(questions[0], 5)  # échauffement (chargement, allocation)
        times = []
        for q in questions:
            t = time.perf_counter()
            r.search(q, 5)
            times.append(time.perf_counter() - t)
        out[name] = {"latency_p50_s": round(statistics.median(times), 2), "latency_max_s": round(max(times), 2)}
        print(name, out[name], flush=True)
    (REPORTS_DIR / "reranker_latency.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    main(p.parse_args().n)
