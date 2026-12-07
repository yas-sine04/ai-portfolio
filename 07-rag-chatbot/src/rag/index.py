"""Construit l'index : documents -> passages -> embeddings -> Qdrant.

Usage : python -m rag.index
"""
from __future__ import annotations

import json
import time

from .chunking import chunk_documents
from .config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION, EMBEDDING_MODEL, INDEX_DIR, REPORTS_DIR
from .corpus import load_documents
from .embeddings import get_embedder
from .vectorstore import VectorStore


def build_index(size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> dict:
    t0 = time.time()
    docs = load_documents()
    chunks = chunk_documents(docs, size, overlap)
    t1 = time.time()
    emb = get_embedder()
    vectors = emb.embed_passages([c.for_embedding() for c in chunks], show_progress=True)
    t2 = time.time()
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    store = VectorStore(INDEX_DIR, COLLECTION)
    store.recreate(emb.dim)
    store.add(chunks, vectors)
    n = store.count()
    store.close()
    lengths = sorted(len(c.text) for c in chunks)
    stats = {"documents": len(docs), "chunks": n, "chunk_size": size, "chunk_overlap": overlap,
             "chunk_chars_median": lengths[len(lengths) // 2], "embedding_model": EMBEDDING_MODEL,
             "embedding_dim": emb.dim, "chunking_s": round(t1 - t0, 1), "embedding_s": round(t2 - t1, 1),
             "total_s": round(time.time() - t0, 1)}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "index_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    print(json.dumps(build_index(), indent=2))
