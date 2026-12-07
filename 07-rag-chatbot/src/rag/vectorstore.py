"""Base vectorielle Qdrant en mode embarqué (fichier local, sans serveur).

Le même code fonctionne avec un serveur Qdrant : il suffit de passer `url=` au lieu de `path=`.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from .chunking import Chunk


class VectorStore:
    def __init__(self, path: Path | str | None = None, collection: str = "docs", url: str | None = None):
        self.collection = collection
        self.client = QdrantClient(url=url) if url else (
            QdrantClient(path=str(path)) if path else QdrantClient(location=":memory:"))

    def recreate(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(self.collection, vectors_config=models.VectorParams(
            size=dim, distance=models.Distance.COSINE))

    def add(self, chunks: list[Chunk], vectors: np.ndarray, batch: int = 256) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("autant de vecteurs que de passages")
        for s in range(0, len(chunks), batch):
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=s + i, vector=v.tolist(), payload=asdict(c))
                for i, (c, v) in enumerate(zip(chunks[s:s + batch], vectors[s:s + batch]))])

    def search(self, vector: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k, with_payload=True).points
        return [(Chunk(**p.payload), float(p.score)) for p in res]

    def count(self) -> int:
        return self.client.count(self.collection).count

    def close(self) -> None:
        self.client.close()
