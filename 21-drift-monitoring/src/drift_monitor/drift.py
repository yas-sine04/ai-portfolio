"""Mesures de dérive avec Evidently : colonnes d'entrée, prédictions et durées réelles."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset
from taxi_eta import data, features

from . import config

INPUTS = config.NUMERICAL + config.CATEGORICAL


def monitoring_frame(df: pd.DataFrame, pred: np.ndarray | None = None) -> pd.DataFrame:
    """Ce qu'un service voit d'une requête, dans une forme lisible pour un tableau de bord."""
    ts = pd.to_datetime(df["pickup_datetime"])
    dist = features.build(df, data.zone_table())["dist_km"].to_numpy()
    pc = pd.to_numeric(df["passenger_count"], errors="coerce")
    out = pd.DataFrame({
        "heure": (ts.dt.hour + ts.dt.minute / 60).to_numpy(),
        "distance_km": dist,
        "jour_semaine": ts.dt.day_of_week.astype(str).to_numpy(),
        "zone_depart": df["PULocationID"].astype(str).to_numpy(),
        "zone_arrivee": df["DOLocationID"].astype(str).to_numpy(),
        "passagers": pc.clip(upper=6).fillna(-1).astype(int).astype(str).replace("-1", "inconnu").to_numpy(),
    })
    if pred is not None:
        out["prediction"] = pred
    if "duration_min" in df:
        out["duree"] = df["duration_min"].to_numpy()
    return out


def _definition() -> DataDefinition:
    return DataDefinition(numerical_columns=config.NUMERICAL + ["prediction", "duree"],
                          categorical_columns=config.CATEGORICAL)


def measure(ref: pd.DataFrame, cur: pd.DataFrame, html: Path | None = None) -> dict:
    """Dérive de chaque colonne d'entrée (méthode et seuil par défaut d'Evidently), des prédictions et des durées."""
    report = Report([DataDriftPreset(columns=INPUTS, drift_share=config.ALERTS["drift_share"]),
                     ValueDrift(column="prediction"), ValueDrift(column="duree")])
    snap = report.run(Dataset.from_pandas(cur, data_definition=_definition()),
                      Dataset.from_pandas(ref, data_definition=_definition()))
    if html is not None:
        html.parent.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(html))
    out = {"colonnes": {}}
    for m in snap.dict()["metrics"]:
        name, value = m["metric_name"], m["value"]
        if name.startswith("DriftedColumnsCount"):
            out["part_colonnes_derive"] = float(value["share"])
            continue
        col = re.search(r"column=([^,]+)", name).group(1)
        method = re.search(r"method=([^,]+)", name).group(1)
        threshold = float(re.search(r"threshold=([0-9.]+)", name).group(1))
        out["colonnes"][col] = {"score": float(value), "methode": method, "seuil": threshold,
                                "derive": bool(float(value) >= threshold)}
    out["alerte_derive"] = out["part_colonnes_derive"] >= config.ALERTS["drift_share"]
    out["derive_prediction"] = out["colonnes"].pop("prediction")["score"]
    out["derive_duree"] = out["colonnes"].pop("duree")["score"]
    return out
