"""Chargement, features et découpage temporel."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DATA, TARGET, TRAIN_FRAC, VALID_FRAC


def load_raw(path: Path | str = RAW_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez scripts/download_data.sh")
    df = pd.read_csv(path)
    expected = {"Time", "Amount", TARGET} | {f"V{i}" for i in range(1, 29)}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features utilisables en temps réel (aucune information du futur)."""
    df = df.copy()
    df["log_amount"] = np.log1p(df["Amount"])
    df["hour"] = (df["Time"] // 3600) % 24
    # Encodage cyclique de l'heure : 23 h et 0 h sont proches.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["is_night"] = df["hour"].between(0, 5).astype(int)
    df["amount_is_round"] = (df["Amount"] % 1 == 0).astype(int)
    df["amount_zero"] = (df["Amount"] == 0).astype(int)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in {TARGET, "Time", "hour"}]


def temporal_split(df: pd.DataFrame, train_frac: float = TRAIN_FRAC, valid_frac: float = VALID_FRAC):
    """Découpe en train / validation / test selon l'ordre chronologique."""
    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Le dataframe doit être trié par Time")
    n = len(df)
    i1, i2 = int(n * train_frac), int(n * (train_frac + valid_frac))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
