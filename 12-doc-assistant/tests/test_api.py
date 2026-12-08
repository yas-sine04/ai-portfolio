import json

from conftest import GOLDEN

REFUSAL = "Je ne sais pas : les documents disponibles ne couvrent pas cette question."


def test_health_and_ui(make_client):
    with make_client()[0] as client:
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["retriever"] == "by_heading | hybrid_rrf" and h["passages"] >= 3
        page = client.get("/")
        assert page.status_code == 200 and "EventSource" in page.text


def test_ask_returns_clickable_citations_and_usage(make_client):
    client, engine, usage = make_client("Le délai est de 15 jours calendaires [1].")
    with client:
        r = client.post("/api/ask", json={"question": "Quel délai pour se rétracter d'une rupture conventionnelle ?"})
        assert r.status_code == 200
        d = r.json()
        assert d["cited"] == [1] and not d["refused"]
        assert d["sources"][0]["url"].startswith("https://travail-emploi.gouv.fr/")
        assert d["sources"][0]["title"] == "La rupture conventionnelle"     # bonne fiche en tête
        assert d["usage"]["prompt_tokens"] == 100 and d["usage"]["total_ms"] >= d["usage"]["retrieval_ms"]
        # le prompt envoyé au LLM contient les extraits numérotés et la question
        user_msg = engine.llm.calls[-1][1]["content"]
        assert "[1] La rupture conventionnelle" in user_msg and "Question :" in user_msg
        s = client.get("/api/usage").json()
        assert s["requests"] == 1 and s["refusal_rate"] == 0 and s["prompt_tokens"] == 100


def test_refusal_is_flagged_and_counted(make_client):
    client, _, _ = make_client(REFUSAL)
    with client:
        d = client.post("/api/ask", json={"question": "Quel est le taux de TVA en restauration ?"}).json()
        assert d["refused"] and d["cited"] == []
        assert client.get("/api/usage").json()["refusal_rate"] == 1.0
        assert 'docassist_requests_total{mode="complet",outcome="refus"} 1.0' in client.get("/metrics").text


def test_input_validation(make_client):
    with make_client()[0] as client:
        assert client.post("/api/ask", json={"question": "a"}).status_code == 422
        assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
        assert client.post("/api/ask", json={}).status_code == 422


def test_streaming_emits_sources_tokens_then_done(make_client):
    client, _, usage = make_client("Quatre jours [1].")
    with client:
        with client.stream("GET", "/api/ask/stream", params={"q": "Combien de jours de congé pour un mariage ?"}) as r:
            body = "".join(r.iter_text())
        events = [b for b in body.split("\n\n") if b.strip()]
        kinds = [e.split("\n")[0].removeprefix("event: ") for e in events]
        assert kinds[0] == "sources" and kinds[-1] == "done" and kinds.count("token") == 3
        done = json.loads(events[-1].split("data: ", 1)[1])
        assert done["answer"] == "Quatre jours [1]." and done["cited"] == [1] and done["usage"]["estimated"]
        assert usage.summary()["requests"] == 1


def test_llm_failure_returns_503(make_client):
    client, engine, _ = make_client()

    def boom(*a, **k):
        raise TimeoutError("délai dépassé")
    engine.llm.chat = boom
    with client:
        r = client.post("/api/ask", json={"question": "Combien de jours de congé pour un mariage ?"})
        assert r.status_code == 503 and "indisponible" in r.json()["detail"]


def test_usage_log_does_not_store_question_text(make_client):
    client, _, usage = make_client()
    with client:
        client.post("/api/ask", json={"question": "Ma question très personnelle ?"})
    rows = usage.db.execute("SELECT * FROM requests").fetchall()
    assert len(rows) == 1 and all("personnelle" not in str(v) for v in rows[0])


def test_retrieval_regression_on_golden_set(retriever):
    """Garde-fou de non-régression : chaque question de référence doit remonter la bonne fiche en tête."""
    for question, doc_id in GOLDEN:
        top = retriever.retrieve(question, 1)[0][0]
        assert top.doc_id == doc_id, question


def test_regression_runner_computes_metrics_and_flags_failures(retriever, monkeypatch, tmp_path):
    from rag.llm import FakeLLM

    from docassist import regression
    from docassist.engine import Engine
    qs = [{"question": q, "expected_doc": d} for q, d in GOLDEN] + [{"question": "Capitale de l'Australie ?",
                                                                        "expected_doc": None}]
    path = tmp_path / "q.json"
    path.write_text(json.dumps(qs))
    monkeypatch.setattr(regression, "QUESTIONS", path)
    report = regression.run(Engine(retriever, FakeLLM("Oui [1]."), k=2))
    assert report["metrics"]["hit_at_k"] == 1.0 and report["metrics"]["cited_when_answered"] == 1.0
    assert report["failures"] == ["refusal_out_of_scope"]     # le faux LLM ne refuse jamais : détecté
