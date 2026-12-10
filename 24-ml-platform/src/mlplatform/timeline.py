"""Relevé d'une démonstration : séries Prometheus, exécutions du contrôleur et versions du registre.

Tout vient des composants eux-mêmes (rien n'est reconstruit) : reports/demo_series.csv pour la figure,
reports/demo.json pour le README.
"""
from __future__ import annotations

import json
import os

import httpx
import pandas as pd

from . import config

PROMETHEUS = os.environ.get("PROMETHEUS_URL", "http://127.0.0.1:9090")
CONTROLLER = os.environ.get("CONTROLEUR_URL", "http://127.0.0.1:8001")
SERIES = {
    "mae": "taxi_mae_glissante_minutes",
    "biais": "taxi_biais_glissant_minutes",
    "version": "taxi_modele_version",
    "pipeline": "plateforme_execution_en_cours",
    "requetes_s": 'sum(rate(taxi_requetes_total{route="predict"}[1m]))',
    "latence_p95_s": "histogram_quantile(0.95, sum by (le) (rate(taxi_latence_secondes_bucket[1m])))",
    "alerte_attente": 'max(ALERTS{alertname="TaxiPerformanceDegradee", alertstate="pending"}) or vector(0)',
    "alerte_active": 'max(ALERTS{alertname="TaxiPerformanceDegradee", alertstate="firing"}) or vector(0)',
}


def query_range(expr: str, start: str, end: str, step: str = "5s") -> pd.Series:
    r = httpx.get(f"{PROMETHEUS}/api/v1/query_range", params={"query": expr, "start": start, "end": end,
                                                               "step": step}, timeout=30)
    r.raise_for_status()
    res = r.json()["data"]["result"]
    if not res:
        return pd.Series(dtype=float)
    v = res[0]["values"]
    return pd.Series([float(x) for _, x in v], index=pd.to_datetime([t for t, _ in v], unit="s", utc=True))


def _first(s: pd.Series, cond) -> str | None:
    hit = s[cond(s)]
    return None if hit.empty else hit.index[0].isoformat()


def collect(start: str, end: str, phases: list[tuple[str, str]] | None = None) -> dict:
    frame = pd.DataFrame({k: query_range(e, start, end) for k, e in SERIES.items()})
    frame.index.name = "horodatage"
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.REPORTS / "demo_series.csv")
    runs = httpx.get(f"{CONTROLLER}/executions", timeout=30).json()
    version = frame["version"].dropna()
    changes = version[version.diff().fillna(0) != 0]
    out = {
        "debut": start, "fin": end, "phases": phases or [],
        "alerte_en_attente": _first(frame["alerte_attente"], lambda s: s > 0),
        "alerte_active": _first(frame["alerte_active"], lambda s: s > 0),
        "changements_de_version": [{"horodatage": t.isoformat(), "version": int(v)} for t, v in changes.items()],
        "versions_servies": sorted({int(v) for v in version.unique()}),
        "latence_p95_ms_max": round(float(frame["latence_p95_s"].max() * 1000), 1),
        "executions": runs["executions"], "journal_alertes": runs["journal"],
    }
    (config.REPORTS / "demo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return out
