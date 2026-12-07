"""Chargement et nettoyage du jeu de données Telco Customer Churn."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ID_COL, RAW_DATA, TARGET

def to_snake(name: str) -> str:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return name.lower()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie le dataframe brut : noms de colonnes, types, valeurs manquantes."""
    df = df.copy()
    df.columns = [to_snake(c) for c in df.columns]

    # TotalCharges contient des chaînes vides pour les clients avec tenure = 0 :
    # ils n'ont encore rien payé, donc 0 est la valeur correcte (et non une imputation).
    df["total_charges"] = pd.to_numeric(df["total_charges"].astype(str).str.strip(), errors="coerce")
    df.loc[df["total_charges"].isna() & (df["tenure"] == 0), "total_charges"] = 0.0

    df["senior_citizen"] = df["senior_citizen"].map({0: "No", 1: "Yes"}).astype(str)
    if TARGET in df.columns:
        df[TARGET] = (df[TARGET].astype(str) == "Yes").astype(int)
    if df[ID_COL].duplicated().any():
        raise ValueError("Identifiants clients dupliqués")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features métier dérivées (utilisables à l'entraînement comme en production)."""
    df = df.copy()
    services = [
        "online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies",
    ]
    df["n_services"] = (df[services] == "Yes").sum(axis=1)
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["total_charges"] / df["tenure"].clip(lower=1), df["monthly_charges"]
    )
    df["tenure_bucket"] = pd.cut(
        df["tenure"], bins=[-1, 6, 12, 24, 48, 1000],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
    ).astype(str)
    df["is_month_to_month"] = (df["contract"] == "Month-to-month").astype(int)
    df["auto_payment"] = df["payment_method"].str.contains("automatic").astype(int)
    return df


def load_dataset(path: Path | str = RAW_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez scripts/download_data.sh")
    return add_features(clean(pd.read_csv(path)))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=[TARGET, ID_COL]), df[TARGET]
