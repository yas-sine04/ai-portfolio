import hashlib
import re

import numpy as np
import pytest

from rag.corpus import Document


class HashingEmbedder:
    """Embedder déterministe sans modèle (sac de mots haché) pour des tests rapides et hors ligne."""
    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts, **_):
        return np.array([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def docs():
    return [
        Document("d1", "La période d'essai", "https://ex.fr/essai", "01/01/2025",
                 "La période d'essai permet d'évaluer le salarié.\nPour un cadre, elle dure au maximum 4 mois. "
                 "Elle peut être renouvelée une fois si un accord de branche le prévoit."),
        Document("d2", "Les congés payés", "https://ex.fr/conges", "01/01/2025",
                 "Le salarié acquiert 2,5 jours ouvrables de congés payés par mois de travail effectif.\n"
                 "La durée totale ne peut excéder 30 jours ouvrables."),
        Document("d3", "Le travail de nuit", "https://ex.fr/nuit", "01/01/2025",
                 "Le travailleur de nuit bénéficie de contreparties sous forme de repos compensateur."),
    ]
