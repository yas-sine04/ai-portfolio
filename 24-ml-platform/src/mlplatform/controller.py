"""Contrôleur : reçoit les alertes d'Alertmanager et lance le pipeline de réentraînement.

- une seule exécution à la fois ; une alerte reçue pendant une exécution est notée, pas empilée ;
- délai de carence entre deux exécutions déclenchées (Alertmanager renvoie l'alerte tant qu'elle dure) ;
- seules les alertes de config.TRIGGER_ALERTS déclenchent ; les autres (latence, dérive) sont journalisées ;
- deux jetons distincts : celui d'Alertmanager n'ouvre que /alertes, celui de l'opérateur n'ouvre que le
  déclenchement manuel (POST /executions). Les deux sont générés par `make secrets`.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import FastAPI, Header, HTTPException
from prometheus_client import Counter, Gauge, make_asgi_app

from . import config

log = logging.getLogger("plateforme.controleur")

ALERTS_RECEIVED = Counter("plateforme_alertes_recues_total", "Alertes reçues d'Alertmanager", ["alerte", "statut"])
RUNS = Counter("plateforme_executions_total", "Exécutions du pipeline", ["declencheur", "decision"])
RUNNING = Gauge("plateforme_execution_en_cours", "1 pendant une exécution du pipeline")
LAST_DURATION = Gauge("plateforme_derniere_execution_secondes", "Durée de la dernière exécution")
LAST_MAE = Gauge("plateforme_derniere_porte_mae_minutes", "MAE mesurées par la dernière porte", ["modele"])


class Controller:
    def __init__(self, run: Callable[[str], dict], cooldown_s: float = config.COOLDOWN_S):
        self.run, self.cooldown_s = run, cooldown_s
        self.lock = threading.Lock()
        self.running: str | None = None
        self.last_end: float | None = None
        self.history: deque[dict] = deque(maxlen=50)
        self.journal: deque[dict] = deque(maxlen=200)

    def note(self, **kw) -> None:
        self.journal.append({"horodatage": datetime.now(UTC).isoformat(timespec="seconds"), **kw})

    def trigger(self, reason: str) -> tuple[bool, str]:
        with self.lock:
            if self.running is not None:
                return False, f"exécution déjà en cours ({self.running})"
            if self.last_end is not None and time.time() - self.last_end < self.cooldown_s:
                left = self.cooldown_s - (time.time() - self.last_end)
                return False, f"délai de carence : encore {left:.0f} s"
            self.running = reason
        RUNNING.set(1)
        threading.Thread(target=self._execute, args=(reason,), daemon=True, name="pipeline").start()
        return True, "exécution lancée"

    def _execute(self, reason: str) -> None:
        t = time.time()
        started = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            out = self.run(reason)
        except Exception as exc:  # noqa: BLE001 - l'échec est un résultat, visible dans /executions et Prometheus
            log.exception("échec du pipeline")
            out = {"declencheur": reason, "decision": "echec", "erreur": f"{type(exc).__name__}: {exc}"}
        out = {"debut": started, "fin": datetime.now(UTC).isoformat(timespec="seconds"), **out}
        RUNS.labels(declencheur=reason.split(":")[0], decision=out.get("decision", "inconnue")).inc()
        LAST_DURATION.set(time.time() - t)
        for k in ("candidat", "champion", "champion_servie", "reference"):
            if out.get(f"mae_{k}") is not None:
                LAST_MAE.labels(modele=k).set(out[f"mae_{k}"])
        with self.lock:
            self.history.append(out)
            self.running = None
            self.last_end = time.time()
        RUNNING.set(0)

    def on_alertmanager(self, payload: dict) -> list[dict]:
        decisions = []
        for a in payload.get("alerts", []):
            name, status = a.get("labels", {}).get("alertname", "?"), a.get("status", "?")
            ALERTS_RECEIVED.labels(alerte=name, statut=status).inc()
            if status == "firing" and name in config.TRIGGER_ALERTS:
                started, why = self.trigger(f"alerte:{name}")
            else:
                started, why = False, "alerte non déclenchante" if status == "firing" else f"statut {status}"
            self.note(alerte=name, statut=status, declenche=started, raison=why)
            decisions.append({"alerte": name, "statut": status, "declenche": started, "raison": why})
        return decisions


def create_app(controller: Controller, token: str | None, alert_token: str | None = None) -> FastAPI:
    app = FastAPI(title="Contrôleur de la plateforme")
    app.mount("/metrics", make_asgi_app())

    def check(authorization: str | None, secret: str | None) -> None:
        expected = f"Bearer {secret}" if secret else None
        if expected is None or authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="jeton requis")

    @app.get("/health")
    def health() -> dict:
        return {"statut": "ok", "en_cours": controller.running}

    @app.post("/alertes")
    def alertes(payload: dict, authorization: str | None = Header(default=None)) -> dict:
        check(authorization, alert_token)
        return {"decisions": controller.on_alertmanager(payload)}

    @app.post("/executions")
    def manual(authorization: str | None = Header(default=None)) -> dict:
        check(authorization, token)
        started, why = controller.trigger("manuel")
        controller.note(alerte=None, statut="manuel", declenche=started, raison=why)
        return {"lance": started, "raison": why}

    @app.get("/executions")
    def executions() -> dict:
        return {"en_cours": controller.running, "executions": list(controller.history),
                "journal": list(controller.journal)}

    return app


def app_from_env() -> FastAPI:
    """Point d'entrée de l'image : uvicorn --factory mlplatform.controller:app_from_env"""
    from . import pipeline
    from .storage import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    lake, ev = Store(config.LAKE_URI), Store(config.EVENTS_URI)
    ctrl = Controller(lambda reason: pipeline.run(lake, ev, trigger=reason, log=log.info))
    return create_app(ctrl, os.environ.get("CONTROLEUR_JETON"), os.environ.get("ALERTES_JETON"))
