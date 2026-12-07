"""API FastAPI de scoring de churn.

Endpoints : /health, /model/info, /predict, /predict/batch, /metrics (Prometheus), / (démo).
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from . import __version__
from .model import ChurnModel
from .schemas import BatchRequest, BatchResponse, Customer, ModelInfo, Prediction

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
log = logging.getLogger("churn_api")

REQUESTS = Counter("churn_api_requests_total", "Requêtes HTTP", ["path", "status"])
LATENCY = Histogram("churn_api_request_seconds", "Latence des requêtes", ["path"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
PREDICTIONS = Counter("churn_api_predictions_total", "Prédictions servies", ["contact_recommended"])
SCORE = Histogram("churn_api_churn_probability", "Distribution des scores (suivi de dérive)",
                  buckets=[i / 10 for i in range(1, 11)])

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = ChurnModel()
    log.info(json.dumps({"event": "model_loaded", "model": app.state.model.model_name,
                         "version": app.state.model.version, "explainer": app.state.model.explainer is not None}))
    yield


app = FastAPI(title="Churn Scoring API", version=__version__, lifespan=lifespan,
              description="Score le risque de résiliation d'un client télécom, recommande (ou non) une "
                          "action de rétention et explique la décision.")


@app.middleware("http")
async def observability(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    path = request.scope.get("route").path if request.scope.get("route") else "unmatched"
    REQUESTS.labels(path, response.status_code).inc()
    LATENCY.labels(path).observe(elapsed)
    response.headers["x-request-id"] = request_id
    if path not in {"/health", "/metrics"}:
        log.info(json.dumps({"event": "request", "request_id": request_id, "path": path,
                             "status": response.status_code, "latency_ms": round(elapsed * 1000, 2)}))
    return response


def log_predictions(preds: list[dict]) -> None:
    """Journal des prédictions (JSONL) : matière première du monitoring de dérive."""
    for p in preds:
        PREDICTIONS.labels(str(p["contact_recommended"]).lower()).inc()
        SCORE.observe(p["churn_probability"])
    target = os.getenv("PREDICTION_LOG")
    if target:
        with open(target, "a") as f:
            for p in preds:
                f.write(json.dumps({"ts": time.time(), **{k: v for k, v in p.items() if k != "reasons"}}) + "\n")


@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfo, tags=["model"])
def model_info() -> ModelInfo:
    m = app.state.model
    return ModelInfo(model_name=m.model_name, model_version=m.version, threshold=m.threshold,
                     features=m.features, test_metrics=m.metrics, trained_at=m.trained_at)


@app.post("/predict", response_model=Prediction, tags=["model"])
def predict(customer: Customer, explain: bool = Query(True, description="Inclure les 3 raisons principales")):
    try:
        pred = app.state.model.predict([customer], explain=explain)[0]
    except Exception as exc:  # erreur interne : on ne divulgue pas la trace au client
        log.exception("prediction_failed")
        raise HTTPException(status_code=500, detail="Erreur interne de prédiction") from exc
    log_predictions([pred])
    return pred


@app.post("/predict/batch", response_model=BatchResponse, tags=["model"])
def predict_batch(req: BatchRequest):
    preds = app.state.model.predict(req.customers, explain=req.explain)
    log_predictions(preds)
    return {"predictions": preds, "n_contact_recommended": sum(p["contact_recommended"] for p in preds)}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")
