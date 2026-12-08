"""API de l'assistant documentaire : FastAPI, réponse complète ou en flux SSE, métriques Prometheus,
journal d'usage, interface web.

Lancer : uvicorn docassist.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .config import USAGE_DB
from .usage import UsageLog

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("docassist")
logging.basicConfig(level=logging.INFO, format='{"ts": "%(asctime)s", "level": "%(levelname)s", "msg": %(message)s}')


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, description="Question en langage naturel")


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("docassist_requests_total", "Questions traitées", ["mode", "outcome"],
                                registry=self.registry)
        self.latency = Histogram("docassist_latency_seconds", "Latence de bout en bout", ["mode"],
                                 buckets=(0.5, 1, 2, 5, 10, 20, 30, 45, 60, 90), registry=self.registry)
        self.tokens = Counter("docassist_tokens_total", "Tokens consommés", ["kind"], registry=self.registry)


def build_default_engine():
    """Assemblage réel : corpus, meilleure récupération du projet 08, LLM compatible OpenAI."""
    from advrag.factory import SpanRetrieverAdapter, build_retriever
    from rag.corpus import load_documents
    from rag.embeddings import get_embedder
    from rag.llm import OpenAICompatibleLLM

    from .config import RETRIEVER_SPEC
    from .engine import Engine
    retriever = build_retriever(RETRIEVER_SPEC, load_documents(), get_embedder())
    return Engine(SpanRetrieverAdapter(retriever), OpenAICompatibleLLM(), spec=RETRIEVER_SPEC)


def create_app(engine=None, usage: UsageLog | None = None) -> FastAPI:
    state: dict = {"engine": engine, "usage": usage, "metrics": Metrics()}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["engine"] is None:
            t = time.perf_counter()
            state["engine"] = build_default_engine()
            log.info(json.dumps(f"moteur prêt en {time.perf_counter() - t:.1f} s ({state['engine'].spec})"))
        if state["usage"] is None:
            state["usage"] = UsageLog(USAGE_DB)
        yield

    app = FastAPI(title="Assistant droit du travail", version="1.0.0", lifespan=lifespan,
                  description="Questions-réponses citées sur les fiches officielles du ministère du Travail.")
    m: Metrics = state["metrics"]

    def record(question: str, out: dict, mode: str) -> None:
        u = out["usage"]
        outcome = "refus" if out["refused"] else "reponse"
        m.requests.labels(mode, outcome).inc()
        m.latency.labels(mode).observe(u["total_ms"] / 1000)
        m.tokens.labels("prompt").inc(u["prompt_tokens"])
        m.tokens.labels("completion").inc(u["completion_tokens"])
        state["usage"].record(question, out["refused"], len(out["cited"]), u["prompt_tokens"],
                              u["completion_tokens"], u["retrieval_ms"], u["total_ms"], u["cost_eur"])
        log.info(json.dumps({"event": "ask", "mode": mode, "outcome": outcome, "n_cited": len(out["cited"]),
                             "total_ms": u["total_ms"], "tokens": u["prompt_tokens"] + u["completion_tokens"]}))

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        eng = state["engine"]
        llm_ok = bool(getattr(eng.llm, "health", lambda: True)())
        return {"status": "ok" if llm_ok else "degraded", "llm": llm_ok, "retriever": eng.spec,
                "passages": len(eng.retriever.retriever.spans) if hasattr(eng.retriever, "retriever") else None}

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict:
        try:
            out = state["engine"].ask(req.question.strip())
        except Exception as exc:  # LLM indisponible, délai dépassé...
            m.requests.labels("complet", "erreur").inc()
            log.error(json.dumps(f"échec : {type(exc).__name__}: {exc}"))
            raise HTTPException(503, "Le modèle de langage est indisponible, réessayez dans un instant.") from exc
        record(req.question, out, "complet")
        return out

    @app.get("/api/ask/stream")
    def ask_stream(q: str = Query(min_length=3, max_length=500)) -> StreamingResponse:
        def events():
            try:
                for kind, data in state["engine"].stream(q.strip()):
                    if kind == "done":
                        record(q, data, "flux")
                    yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            except Exception as exc:
                m.requests.labels("flux", "erreur").inc()
                log.error(json.dumps(f"échec du flux : {type(exc).__name__}: {exc}"))
                yield f"event: error\ndata: {json.dumps({'detail': 'Le modèle de langage est indisponible.'})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/usage")
    def usage_summary() -> dict:
        return state["usage"].summary()

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{1000 * (time.perf_counter() - t):.1f}"
        return response

    return app


app = create_app()
