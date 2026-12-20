"""Embeddings multilingues (E5). Les modèles E5 attendent les préfixes « query: » et « passage: »."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import EMBEDDING_MODEL


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        # get_embedding_dimension remplace get_sentence_embedding_dimension dans les versions récentes.
        dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = dim()
        self.e5 = "e5" in model_name.lower()

    def _prefix(self, texts: list[str], kind: str) -> list[str]:
        return [f"{kind}: {t}" for t in texts] if self.e5 else texts

    def embed_passages(self, texts: list[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        return self.model.encode(self._prefix(texts, "passage"), batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=show_progress, convert_to_numpy=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(self._prefix([text], "query"), normalize_embeddings=True, convert_to_numpy=True)[0]


@lru_cache(maxsize=2)
def get_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    return Embedder(model_name)
