import json

import httpx
import pytest

from rag.chunking import Chunk, chunk_documents
from rag.llm import FakeLLM, OpenAICompatibleLLM
from rag.pipeline import DenseRetriever, RAGPipeline, extract_citations, is_refusal
from rag.vectorstore import VectorStore


def completion(text="ok [1]"):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            "model": "m"}


def test_llm_client_parses_and_retries_on_5xx():
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, json=completion("bonjour"))

    llm = OpenAICompatibleLLM("http://llm/v1", "m", transport=httpx.MockTransport(handler))
    r = llm.chat([{"role": "user", "content": "x"}], max_tokens=5)
    assert r.text == "bonjour" and r.prompt_tokens == 12 and len(calls) == 2
    assert calls[0]["max_tokens"] == 5 and calls[0]["temperature"] == 0.0


def test_llm_client_does_not_retry_on_4xx():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad"})

    llm = OpenAICompatibleLLM("http://llm/v1", "m", transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        llm.chat([{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_llm_stream():
    sse = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}\n\n" for t in ["Bon", "jour"])
    llm = OpenAICompatibleLLM("http://llm/v1", "m", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text=sse + "data: [DONE]\n\n")))
    assert "".join(llm.stream([{"role": "user", "content": "x"}])) == "Bonjour"


def test_extract_citations():
    assert extract_citations("A [2]. B [1][2]. C [7] [0]", 4) == [2, 1]


class StaticRetriever:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, q, k):
        return self.hits[:k]


HITS = [(Chunk("a-0", "a", "Titre A", "https://a", "Texte A", 0), 0.9),
        (Chunk("b-0", "b", "Titre B", "https://b", "Texte B", 0), 0.8)]


def test_pipeline_numbers_context_and_tracks_citations():
    llm = FakeLLM("La durée est de 4 mois [2].")
    a = RAGPipeline(StaticRetriever(HITS), llm, k=2).ask("Durée ?")
    user = llm.calls[0][1]["content"]
    assert "[1] Titre A\nTexte A" in user and "[2] Titre B\nTexte B" in user and "Question : Durée ?" in user
    assert a.cited == [2] and [s.url for s in a.cited_sources] == ["https://b"] and not a.refused
    assert a.usage == {"prompt_tokens": 100, "completion_tokens": 10}


def test_pipeline_detects_refusal():
    a = RAGPipeline(StaticRetriever(HITS), FakeLLM("Je ne sais pas : les documents disponibles ne couvrent pas "
                                                    "cette question.")).ask("TVA ?")
    assert a.refused and a.cited == []


def test_empty_question_rejected():
    with pytest.raises(ValueError):
        RAGPipeline(StaticRetriever(HITS), FakeLLM()).ask("   ")


def test_end_to_end_with_qdrant(docs, embedder):
    """Découpage réel + Qdrant en mémoire + embedder haché + LLM simulé."""
    chunks = chunk_documents(docs, size=120, overlap=20)
    store = VectorStore(collection="t")
    store.recreate(embedder.dim)
    store.add(chunks, embedder.embed_passages([c.for_embedding() for c in chunks]))
    assert store.count() == len(chunks)
    pipe = RAGPipeline(DenseRetriever(embedder, store), FakeLLM(), k=2)
    a = pipe.ask("Combien de jours de congés payés par mois ?")
    assert a.sources[0].url == "https://ex.fr/conges"
    assert a.cited == [1] and a.timings["total_s"] >= 0
    store.close()


def test_late_refusal_counts_as_refusal():
    # Le modèle commence à répondre puis refuse : c'est un refus, pas une réponse.
    text = "La durée n'est pas précisée [1]. Je ne sais pas : les documents disponibles ne couvrent pas cette question."
    assert is_refusal(text)
    assert not is_refusal("Le délai est de 15 jours calendaires [1].")
