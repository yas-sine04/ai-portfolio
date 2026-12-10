"""Service de prédiction instrumenté pour Prometheus.

Il expose, en plus de /predict :
- POST /retour : la durée réelle d'une course terminée. Pour un taxi, la vérité arrive quelques minutes
  après la prédiction : la performance se mesure donc en continu, sans attendre ;
- GET /metrics : requêtes, latence, distribution des prédictions, MAE et biais glissants (sur les derniers
  retours), PSI glissants des entrées par rapport au mois de référence.

Le service ne dépend que du module de variables du projet 19, de LightGBM et de prometheus-client : il est
copié seul dans l'image (voir monitoring/service/Dockerfile).
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field
from taxi_eta import features

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/srv/model"))
WINDOW_FEEDBACK = int(os.environ.get("FENETRE_RETOURS", 2000))      # retours pour la MAE glissante
WINDOW_DRIFT = int(os.environ.get("FENETRE_DERIVE", 5000))          # requêtes pour le PSI glissant
DRIFT_EVERY = 500
MIN_DRIFT = 2000            # pas de PSI publié sur une fenêtre plus petite (bruit au démarrage)

REQUESTS = Counter("taxi_requetes_total", "Requêtes reçues", ["route", "statut"])
LATENCY = Histogram("taxi_latence_secondes", "Latence de /predict", buckets=(.005, .01, .02, .05, .1, .2, .5, 1, 2))
PREDICTIONS = Histogram("taxi_prediction_minutes", "Durées prédites",
                        buckets=(5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120))
ABS_ERROR = Histogram("taxi_erreur_absolue_minutes", "Erreur absolue des courses terminées",
                      buckets=(1, 2, 3, 5, 8, 12, 20, 30, 60))
MAE = Gauge("taxi_mae_glissante_minutes", "MAE sur les derniers retours")
BIAS = Gauge("taxi_biais_glissant_minutes", "Biais moyen (prédiction − réel) sur les derniers retours")
FEEDBACKS = Gauge("taxi_retours_fenetre", "Retours dans la fenêtre glissante")
PSI = Gauge("taxi_derive_psi", "PSI glissant d'une entrée par rapport au mois de référence", ["colonne"])
INFO = Gauge("taxi_modele_info", "Modèle servi", ["modele"])


def psi(ref_share: np.ndarray, counts: np.ndarray) -> float:
    r = np.clip(ref_share, 1e-4, None)
    n = np.clip(counts / max(counts.sum(), 1), 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))


class Model:
    def __init__(self, path: Path):
        self.booster = lgb.Booster(model_file=str(path / "model.txt"))
        self.meta = json.loads((path / "meta.json").read_text())
        self.zones = pd.read_csv(path / "zones.csv", index_col="LocationID")
        self.reference = json.loads((path / "reference.json").read_text())

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        X = features.build(df, self.zones)
        raw = self.booster.predict(X[self.meta["features"]])
        minutes = np.exp(raw) if self.meta["log_target"] else raw
        return np.clip(minutes, self.meta["min_minutes"], self.meta["max_minutes"]), X


class Monitor:
    """État glissant du service : prédictions en attente de leur durée réelle, fenêtres de retours et d'entrées."""

    def __init__(self, reference: dict):
        self.ref = reference
        self.lock = threading.Lock()
        self.pending: OrderedDict[str, float] = OrderedDict()
        self.errors: deque[float] = deque(maxlen=WINDOW_FEEDBACK)
        self.inputs: dict[str, deque] = {c: deque(maxlen=WINDOW_DRIFT) for c in reference["colonnes"]}
        self.seen = 0

    def record_inputs(self, X: pd.DataFrame) -> None:
        pc = pd.Series(X["passenger_count"], dtype="float64").clip(upper=6).fillna(-1)     # -1 : inconnu
        values = {"heure": X["hour"].to_numpy() + X["minute_of_day"].to_numpy() % 60 / 60,
                  "distance_km": X["dist_km"].to_numpy(), "zone_depart": X["PULocationID"].to_numpy(),
                  "passagers": pc.to_numpy()}
        with self.lock:
            for col, window in self.inputs.items():           # colonnes de la référence embarquée
                window.extend(values[col].tolist())
            self.seen += len(X)
            if self.seen >= DRIFT_EVERY and len(next(iter(self.inputs.values()))) >= min(MIN_DRIFT, WINDOW_DRIFT):
                self.seen = 0
                for col, spec in self.ref["colonnes"].items():
                    counts = np.histogram(np.asarray(self.inputs[col]), np.asarray(spec["bornes"]))[0]
                    PSI.labels(colonne=col).set(psi(np.asarray(spec["parts"]), counts))

    def remember(self, ids: list[str], preds: np.ndarray) -> None:
        with self.lock:
            for i, p in zip(ids, preds, strict=True):
                self.pending[i] = float(p)
            while len(self.pending) > 200_000:
                self.pending.popitem(last=False)

    def feedback(self, items: list[tuple[str, float]]) -> int:
        n = 0
        with self.lock:
            for i, real in items:
                pred = self.pending.pop(i, None)
                if pred is None:
                    continue
                self.errors.append(pred - real)
                ABS_ERROR.observe(abs(pred - real))
                n += 1
            if self.errors:
                e = np.asarray(self.errors)
                MAE.set(float(np.abs(e).mean()))
                BIAS.set(float(e.mean()))
                FEEDBACKS.set(len(e))
        return n


class Course(BaseModel):
    pickup_datetime: datetime
    PULocationID: int = Field(ge=1, le=263)
    DOLocationID: int = Field(ge=1, le=263)
    passenger_count: float | None = None


class Requete(BaseModel):
    courses: list[Course] = Field(min_length=1, max_length=1000)


class Retour(BaseModel):
    id: str
    duree_reelle_min: float = Field(gt=0, le=600)


class Retours(BaseModel):
    retours: list[Retour] = Field(min_length=1, max_length=5000)


def create_app(model_dir: Path = MODEL_DIR) -> FastAPI:
    model = Model(model_dir)
    monitor = Monitor(model.reference)
    INFO.labels(modele=model.reference.get("modele", "inconnu")).set(1)
    app = FastAPI(title="Durée de course (suivi)")
    app.mount("/metrics", make_asgi_app())

    @app.get("/health")
    def health() -> dict:
        return {"statut": "ok", "modele": model.reference.get("modele")}

    @app.post("/predict")
    def predict(req: Requete) -> dict:
        t = time.perf_counter()
        df = pd.DataFrame([c.model_dump() for c in req.courses])
        df["passenger_count"] = pd.to_numeric(df["passenger_count"], errors="coerce")
        preds, X = model.predict(df)
        ids = [uuid.uuid4().hex for _ in range(len(df))]
        monitor.remember(ids, preds)
        monitor.record_inputs(X)
        for p in preds:
            PREDICTIONS.observe(float(p))
        LATENCY.observe(time.perf_counter() - t)
        REQUESTS.labels(route="predict", statut="200").inc()
        return {"ids": ids, "duree_min": [round(float(p), 2) for p in preds]}

    @app.post("/retour")
    def retour(r: Retours) -> dict:
        n = monitor.feedback([(x.id, x.duree_reelle_min) for x in r.retours])
        REQUESTS.labels(route="retour", statut="200").inc()
        return {"pris_en_compte": n}

    return app


def reference_histograms(frame: pd.DataFrame, label: str) -> dict:
    """Répartition de référence des entrées suivies en ligne (heure, distance, zone de départ, passagers)."""
    specs = {"heure": np.arange(0, 25, 1.0), "distance_km": np.array([0, 1, 2, 3, 5, 8, 12, 20, 30, 80.0]),
             "zone_depart": np.arange(0.5, 264.5, 1.0), "passagers": np.arange(-1.5, 7.5, 1.0)}
    values = {"heure": frame["heure"].to_numpy(), "distance_km": frame["distance_km"].to_numpy(),
              "zone_depart": frame["zone_depart"].astype(int).to_numpy(),
              "passagers": frame["passagers"].replace("inconnu", "-1").astype(int).to_numpy()}
    cols = {}
    for c, bins in specs.items():
        counts = np.histogram(values[c], bins)[0].astype(float)
        cols[c] = {"bornes": bins.tolist(), "parts": (counts / counts.sum()).tolist()}
    return {"modele": label, "colonnes": cols}


if os.environ.get("MODEL_DIR") or __name__ == "__main__":   # uvicorn service:app dans l'image
    app = create_app()
