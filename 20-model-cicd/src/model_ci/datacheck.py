"""Contrat de données : un mois brut est-il utilisable pour entraîner ou évaluer ?

Chaque contrôle rend une valeur mesurée, un seuil et un verdict. Un seul échec bloque la suite du pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from taxi_eta import config as tconfig

from . import config

_KINDS = {"datetime": pd.api.types.is_datetime64_any_dtype, "integer": pd.api.types.is_integer_dtype,
          "number": pd.api.types.is_numeric_dtype}


def psi(ref: np.ndarray, new: np.ndarray, bins: np.ndarray) -> float:
    """Population Stability Index entre deux échantillons, sur des intervalles fixés."""
    r = np.histogram(ref, bins)[0].astype(float)
    n = np.histogram(new, bins)[0].astype(float)
    r = np.clip(r / r.sum(), 1e-4, None)
    n = np.clip(n / n.sum(), 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))


def _profile(df: pd.DataFrame, month: str) -> dict:
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthBegin(1)
    minutes = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    known = df["PULocationID"].between(1, 263) & df["DOLocationID"].between(1, 263)
    return {
        "minutes": minutes.to_numpy(),
        "hours": df["tpep_pickup_datetime"].dt.hour.to_numpy(),
        "pu": df["PULocationID"].to_numpy(dtype=float), "do": df["DOLocationID"].to_numpy(dtype=float),
        "n": len(df),
        "part_duree_valide": float(minutes.between(tconfig.MIN_MINUTES, tconfig.MAX_MINUTES).mean()),
        "part_zones_connues": float(known.mean()),
        "part_dans_le_mois": float(((df["tpep_pickup_datetime"] >= start) & (df["tpep_pickup_datetime"] < end)).mean()),
        "part_zones_manquantes": float(df[["PULocationID", "DOLocationID"]].isna().any(axis=1).mean()),
    }


def _check(name: str, value: float, op: str, threshold: float) -> dict:
    ok = value >= threshold if op == ">=" else value <= threshold
    return {"controle": name, "valeur": round(float(value), 4), "condition": f"{op} {threshold}", "ok": bool(ok)}


def validate(path: Path, month: str, reference_path: Path, reference_month: str) -> dict:
    c = config.DATA_CONTRACT
    checks = []
    schema = pq.read_schema(path)
    missing = [col for col in c["colonnes"] if col not in schema.names]
    checks.append({"controle": "colonnes requises présentes", "valeur": ", ".join(missing) or "toutes",
                   "condition": "aucune manquante", "ok": not missing})
    if missing:
        return {"mois": month, "ok": False, "controles": checks}
    df = pd.read_parquet(path, columns=list(c["colonnes"]))
    bad_types = [col for col, kind in c["colonnes"].items() if not _KINDS[kind](df[col])]
    checks.append({"controle": "types des colonnes", "valeur": ", ".join(bad_types) or "conformes",
                   "condition": "conformes au contrat", "ok": not bad_types})
    if bad_types:
        return {"mois": month, "ok": False, "controles": checks}
    ref = pd.read_parquet(reference_path, columns=list(c["colonnes"]))
    p, pr = _profile(df, month), _profile(ref, reference_month)
    checks += [
        _check("volume relatif au mois de référence", p["n"] / pr["n"], ">=", c["volume_relatif_min"]),
        _check("volume relatif au mois de référence (plafond)", p["n"] / pr["n"], "<=", c["volume_relatif_max"]),
        _check("part des durées entre 1 et 120 min", p["part_duree_valide"], ">=", c["part_duree_valide_min"]),
        _check("part des zones connues (1 à 263)", p["part_zones_connues"], ">=", c["part_zones_connues_min"]),
        _check("part des prises en charge dans le mois", p["part_dans_le_mois"], ">=", c["part_dans_le_mois_min"]),
        _check("part des zones manquantes", p["part_zones_manquantes"], "<=", c["part_zones_manquantes_max"]),
    ]
    lo, hi = tconfig.MIN_MINUTES, tconfig.MAX_MINUTES
    valid = (p["minutes"] >= lo) & (p["minutes"] <= hi)
    valid_r = (pr["minutes"] >= lo) & (pr["minutes"] <= hi)
    med, med_r = np.median(p["minutes"][valid]), np.median(pr["minutes"][valid_r])
    checks.append(_check("écart relatif de la durée médiane", abs(med - med_r) / med_r, "<=",
                         c["ecart_mediane_duree_max"]))
    checks.append(_check("PSI de la durée (courses valides)", psi(pr["minutes"][valid_r], p["minutes"][valid],
                                                                  np.arange(0, 125, 5)), "<=", c["psi_max"]))
    checks.append(_check("PSI de l'heure de prise en charge", psi(pr["hours"], p["hours"], np.arange(0, 25)), "<=",
                         c["psi_max"]))
    # Contrat v2 : répartition des courses entre les 263 zones. Ajouté après l'évaluation initiale, où des
    # identifiants décalés d'un cran passaient tous les autres contrôles (voir README).
    zones = np.arange(0.5, 264.5)
    for col, label in [("pu", "de départ"), ("do", "d'arrivée")]:
        checks.append(_check(f"PSI de la zone {label}", psi(pr[col], p[col], zones), "<=", c["psi_max"]))
    return {"mois": month, "lignes": p["n"], "ok": all(ch["ok"] for ch in checks), "controles": checks}
