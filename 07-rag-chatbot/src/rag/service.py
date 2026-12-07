"""Assemblage par défaut : index Qdrant local + embeddings E5 + LLM compatible OpenAI."""
from __future__ import annotations

from functools import lru_cache

from .config import COLLECTION, INDEX_DIR, QDRANT_URL, TOP_K
from .embeddings import get_embedder
from .llm import OpenAICompatibleLLM
from .pipeline import DenseRetriever, RAGPipeline
from .vectorstore import VectorStore


@lru_cache(maxsize=1)
def default_pipeline(k: int = TOP_K) -> RAGPipeline:
    if QDRANT_URL:
        store = VectorStore(collection=COLLECTION, url=QDRANT_URL)
    elif INDEX_DIR.exists():
        store = VectorStore(INDEX_DIR, COLLECTION)
    else:
        raise FileNotFoundError("Index absent : lancez d'abord `python -m rag.index`")
    return RAGPipeline(DenseRetriever(get_embedder(), store), OpenAICompatibleLLM(), k=k)
