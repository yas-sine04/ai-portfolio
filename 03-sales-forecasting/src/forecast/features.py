"""Features pour le modèle global LightGBM.

Stratégie « directe » : tous les lags sont >= HORIZON (28 jours). Au moment de prévoir les 28
prochains jours, toutes les features sont donc connues, sans prévision récursive ni fuite du futur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON

LAGS = [HORIZON, HORIZON + 7, HORIZON + 14, HORIZON + 21, HORIZON + 28, 364]
ROLL_WINDOWS = [7, 28, 56, 112]
CATEGORICAL = ["store_id", "dept_id", "state_id", "event"]


def add_calendar(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["dow"] = d.dt.day_of_week
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["year"] = d.dt.year
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    ev = holidays.drop_duplicates("date").set_index("date")["event"]
    df["event"] = d.map(ev).fillna("none")
    df["event_tomorrow"] = (d + pd.Timedelta(days=1)).isin(ev.index).astype(int)
    df["event_yesterday"] = (d - pd.Timedelta(days=1)).isin(ev.index).astype(int)
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Lags et statistiques glissantes de log1p(units), calculés par série."""
    df = df.sort_values(["series_id", "date"]).copy()
    df["y"] = np.log1p(df["units"])
    g = df.groupby("series_id", observed=True)["y"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    base = g.shift(HORIZON)
    gb = base.groupby(df["series_id"], observed=True)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = gb.transform(lambda s, w=w: s.rolling(w, min_periods=w // 2).mean())
    df["roll_std_28"] = gb.transform(lambda s: s.rolling(28, min_periods=14).std())
    # Profil du jour de la semaine : moyenne des 4 mêmes jours connus (lags 28, 35, 42, 49)
    df["same_dow_mean_4"] = df[[f"lag_{l}" for l in LAGS[:4]]].mean(axis=1)
    df["trend_28_112"] = df["roll_mean_28"] - df["roll_mean_112"]
    df["price_change"] = df["price_index"] / df.groupby("series_id", observed=True)["price_index"].transform(
        lambda s: s.shift(HORIZON).rolling(56, min_periods=7).mean()) - 1
    return df


def build_features(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    out = add_lags(add_calendar(df, holidays))
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    return out


def feature_names(df: pd.DataFrame) -> list[str]:
    drop = {"series_id", "date", "units", "revenue", "y"}
    return [c for c in df.columns if c not in drop]
