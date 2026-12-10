"""Service de prédiction : il sert la version « champion » du registre et la remplace à chaud quand l'alias bouge.

- POST /predict : durées prédites ; chaque prédiction est journalisée (stockage, par lots) avec sa version ;
- POST /retour : durée réelle d'une course terminée → MAE et biais glissants, journal des retours ;
- GET /metrics : métriques Prometheus (mêmes noms que le projet 21, plus la version servie) ;
- un fil de fond relit l'alias toutes les 15 s ; la nouvelle version est chargée à côté, puis échangée d'un coup :
  aucune requête n'attend le chargement et aucune n'est servie par un modèle à moitié chargé.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from . import config, drift, events, registry
from .storage import Store

log = logging.getLogger("plateforme.service")

REQUESTS = Counter("taxi_requetes_total", "Requêtes reçues", ["route", "statut"])
LATENCY = Histogram("taxi_latence_secondes", "Latence de /predict", buckets=(.005, .01, .02, .05, .1, .2, .5, 1, 2))
PREDICTIONS = Histogram("taxi_prediction_minutes", "Durées prédites",
                        buckets=(5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120))
MAE = Gauge("taxi_mae_glissante_minutes", "MAE sur les derniers retours")
BIAS = Gauge("taxi_biais_glissant_minutes", "Biais moyen (prédiction − réel) sur les derniers retours")
FEEDBACKS = Gauge("taxi_retours_fenetre", "Retours dans la fenêtre glissante")
PSI = Gauge("taxi_derive_psi", "PSI glissant d'une entrée par rapport à la fenêtre du modèle servi", ["colonne"])
VERSION = Gauge("taxi_modele_version", "Version du registre actuellement servie")
RELOADS = Counter("taxi_rechargements_total", "Changements de version servie", ["resultat"])
EVENTS_WRITTEN = Gauge("taxi_evenements_ecrits", "Événements écrits dans le stockage", ["type"])
EVENTS_FAILED = Gauge("taxi_evenements_echecs", "Écritures d'événements en échec (lots gardés en mémoire)")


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


class Monitor:
    """Prédictions en attente de leur durée réelle, fenêtres glissantes des erreurs et des entrées."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pending: OrderedDict[str, float] = OrderedDict()
        self.errors: deque[float] = deque(maxlen=config.WINDOW_FEEDBACK)
        self.inputs = {c: deque(maxlen=config.WINDOW_DRIFT) for c in drift.BINS}
        self.since_psi = 0

    def remember(self, ids: list[str], preds: np.ndarray) -> None:
        with self.lock:
            self.pending.update(zip(ids, map(float, preds), strict=True))
            while len(self.pending) > 200_000:
                self.pending.popitem(last=False)

    def record_inputs(self, X: pd.DataFrame, reference: dict | None) -> None:
        values = drift.inputs(X)
        with self.lock:
            for c, w in self.inputs.items():
                w.extend(values[c].tolist())
            self.since_psi += len(X)
            full = len(self.inputs["heure"]) >= min(2000, config.WINDOW_DRIFT)
            if reference is None or self.since_psi < 500 or not full:
                return
            self.since_psi = 0
            for c, spec in reference["colonnes"].items():
                counts = np.histogram(np.asarray(self.inputs[c]), np.asarray(spec["bornes"]))[0]
                PSI.labels(colonne=c).set(drift.psi(np.asarray(spec["parts"]), counts))

    def reset_inputs(self) -> None:
        with self.lock:                       # nouvelle référence : on repart d'une fenêtre vide
            for w in self.inputs.values():
                w.clear()
            self.since_psi = 0

    def feedback(self, items: list[tuple[str, float]]) -> list[str]:
        matched = []
        with self.lock:
            for i, real in items:
                pred = self.pending.pop(i, None)
                if pred is None:
                    continue
                self.errors.append(pred - real)
                matched.append(i)
            if self.errors:
                e = np.asarray(self.errors)
                MAE.set(float(np.abs(e).mean()))
                BIAS.set(float(e.mean()))
                FEEDBACKS.set(len(e))
        return matched


class Server:
    """Modèle servi et rechargement à chaud depuis le registre."""

    def __init__(self, event_store: Store | None, poll_s: float = config.POLL_S):
        self.model: registry.Booster | None = None
        self.monitor = Monitor()
        self.log = EventLogMetrics(events.EventLog(event_store))
        self.poll_s = poll_s
        self._stop = threading.Event()
        self.swap_lock = threading.Lock()

    def refresh(self) -> bool:
        """Charge la version « champion » si elle a changé. Vrai si la version servie a changé."""
        version = registry.alias_version("champion")
        if version is None or (self.model is not None and self.model.version == version):
            return False
        with self.swap_lock:
            try:
                new = registry.load_booster(version)
            except Exception:  # noqa: BLE001 - on garde la version en service
                RELOADS.labels(resultat="echec").inc()
                log.exception("chargement de la version %s impossible", version)
                return False
            old, self.model = self.model, new                # échange atomique de la référence
        if old is not None:
            self.monitor.reset_inputs()
        VERSION.set(version)
        RELOADS.labels(resultat="ok").inc()
        log.info("version servie : %s (avant : %s)", version, None if old is None else old.version)
        return True

    def start(self) -> Server:
        def loop():
            while not self._stop.wait(self.poll_s):
                try:
                    self.refresh()
                except Exception:  # noqa: BLE001 - registre injoignable : on réessaie au tour suivant
                    log.exception("lecture du registre impossible")
        self.log.start()
        threading.Thread(target=loop, daemon=True, name="rechargement").start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self.log.close()


class EventLogMetrics:
    """Journal d'événements, avec ses compteurs exposés à Prometheus."""

    def __init__(self, inner: events.EventLog):
        self.inner = inner

    def add(self, kind: str, rows: list[dict]) -> None:
        self.inner.add(kind, rows)
        self._export()

    def _export(self) -> None:
        for k, v in self.inner.written.items():
            EVENTS_WRITTEN.labels(type=k).set(v)
        EVENTS_FAILED.set(self.inner.failures)

    def start(self) -> None:
        self.inner.start()

    def close(self) -> None:
        self.inner.close()
        self._export()


def create_app(event_store: Store | None = None, poll_s: float = config.POLL_S, wait_s: float = 300) -> FastAPI:
    server = Server(event_store, poll_s)
    deadline = time.time() + wait_s
    while True:                                              # au démarrage, le registre peut être en retard
        try:
            server.refresh()
        except Exception:  # noqa: BLE001
            log.warning("registre injoignable, nouvel essai dans 5 s")
        if server.model is not None or time.time() > deadline:
            break
        time.sleep(min(5, poll_s))
    if server.model is None:
        raise RuntimeError("aucune version « champion » dans le registre")
    server.start()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        server.stop()                                        # dernier lot d'événements écrit avant l'arrêt

    app = FastAPI(title="Durée de course (plateforme)", lifespan=lifespan)
    app.state.server = server
    app.mount("/metrics", make_asgi_app())

    @app.get("/health")
    def health() -> dict:
        return {"statut": "ok", "version": server.model.version}

    @app.post("/predict")
    def predict(req: Requete) -> dict:
        t = time.perf_counter()
        model = server.model                                 # une seule version pour toute la requête
        df = pd.DataFrame([c.model_dump() for c in req.courses])
        df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"]).dt.tz_localize(None)
        df["passenger_count"] = pd.to_numeric(df["passenger_count"], errors="coerce")
        try:
            preds, X = model.predict(df)
        except ValueError as exc:
            REQUESTS.labels(route="predict", statut="422").inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        ids = [uuid.uuid4().hex for _ in range(len(df))]
        server.monitor.remember(ids, preds)
        server.monitor.record_inputs(X, model.reference)
        now = events.wall_clock()
        server.log.add("predictions", [
            {"id": i, "horodatage": now, "pickup_datetime": r.pickup_datetime, "PULocationID": int(r.PULocationID),
             "DOLocationID": int(r.DOLocationID), "passenger_count": r.passenger_count,
             "prediction_min": float(p), "version": model.version}
            for i, r, p in zip(ids, df.itertuples(), preds, strict=True)])
        for p in preds:
            PREDICTIONS.observe(float(p))
        LATENCY.observe(time.perf_counter() - t)
        REQUESTS.labels(route="predict", statut="200").inc()
        return {"ids": ids, "duree_min": [round(float(p), 2) for p in preds], "version": model.version}

    @app.post("/retour")
    def retour(r: Retours) -> dict:
        items = [(x.id, x.duree_reelle_min) for x in r.retours]
        matched = set(server.monitor.feedback(items))
        now = events.wall_clock()
        server.log.add("retours", [{"id": i, "horodatage": now, "duree_reelle_min": d}
                                   for i, d in items if i in matched])
        REQUESTS.labels(route="retour", statut="200").inc()
        return {"pris_en_compte": len(matched)}

    return app


def app_from_env() -> FastAPI:
    """Point d'entrée de l'image : uvicorn --factory mlplatform.serving:app_from_env"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app(Store(config.EVENTS_URI))
