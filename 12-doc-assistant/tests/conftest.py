import hashlib

import numpy as np
import pytest
from advrag.chunkers import chunk_corpus
from advrag.factory import SpanRetrieverAdapter, build_retriever
from fastapi.testclient import TestClient
from rag.corpus import Document
from rag.llm import FakeLLM

from docassist.api import create_app
from docassist.engine import Engine
from docassist.usage import UsageLog

DOCS = [
    Document("conges", "Les congés payés", "https://travail-emploi.gouv.fr/les-conges-payes", "2025",
             "Acquisition des congés\nLe salarié acquiert 2,5 jours ouvrables de congés payés par mois de travail "
             "effectif chez le même employeur.\nLa durée totale ne peut excéder 30 jours ouvrables."),
    Document("rupture", "La rupture conventionnelle", "https://travail-emploi.gouv.fr/la-rupture-conventionnelle",
             "2025", "Délai de rétractation\nChaque partie dispose d'un délai de 15 jours calendaires pour se "
             "rétracter après la signature de la convention de rupture."),
    Document("mariage", "Les congés pour événements familiaux", "https://travail-emploi.gouv.fr/evenements-familiaux",
             "2025", "Mariage et PACS\nLe salarié bénéficie de 4 jours de congé pour son mariage ou la conclusion "
             "d'un pacte civil de solidarité."),
]
GOLDEN = [("Combien de jours de congés payés par mois de travail ?", "conges"),
          ("Délai pour se rétracter d'une rupture conventionnelle ?", "rupture"),
          ("Combien de jours de congé pour un mariage ?", "mariage")]


class HashingEmbedder:
    """Embedder déterministe (sacs de mots hachés) : pas de téléchargement de modèle dans les tests."""
    model_name = "hashing-256"

    def _vec(self, text):
        v = np.zeros(256, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,?!").encode()).hexdigest(), 16) % 256] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_passages(self, texts, show_progress=False):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def retriever():
    spans = chunk_corpus(DOCS, "by_heading", 300, 50)
    return SpanRetrieverAdapter(build_retriever("by_heading | hybrid_rrf", DOCS, HashingEmbedder(), spans=spans,
                                                cache=False))


@pytest.fixture
def make_client(retriever):
    def _make(answer=None):
        engine = Engine(retriever, FakeLLM(answer), k=2, spec="by_heading | hybrid_rrf")
        usage = UsageLog(":memory:")
        return TestClient(create_app(engine, usage)), engine, usage
    return _make
