"""Référence de dérive d'un modèle (répartition des entrées de sa fenêtre d'apprentissage) et PSI.

La référence voyage avec la version du modèle (artefact reference.json de son run) : après une promotion, le
service compare le trafic à la fenêtre du nouveau champion, pas à celle de l'ancien.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BINS = {"heure": np.arange(0, 25, 1.0), "distance_km": np.array([0, 1, 2, 3, 5, 8, 12, 20, 30, 80.0]),
        "zone_depart": np.arange(0.5, 264.5, 1.0), "passagers": np.arange(-1.5, 7.5, 1.0)}


def inputs(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Valeurs suivies, calculées depuis les variables du modèle (taxi_eta.features.build)."""
    pc = pd.Series(X["passenger_count"], dtype="float64").clip(upper=6).fillna(-1)     # -1 : inconnu
    return {"heure": X["minute_of_day"].to_numpy() / 60, "distance_km": X["dist_km"].to_numpy(),
            "zone_depart": X["PULocationID"].to_numpy(dtype=float), "passagers": pc.to_numpy()}


def reference(X: pd.DataFrame, label: str) -> dict:
    cols = {}
    for c, v in inputs(X).items():
        counts = np.histogram(v, BINS[c])[0].astype(float)
        cols[c] = {"bornes": BINS[c].tolist(), "parts": (counts / max(counts.sum(), 1)).tolist()}
    return {"modele": label, "colonnes": cols}


def psi(ref_share: np.ndarray, counts: np.ndarray) -> float:
    r = np.clip(np.asarray(ref_share, float), 1e-4, None)
    n = np.clip(counts / max(counts.sum(), 1), 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))
