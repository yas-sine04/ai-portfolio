"""Découpage du flux de courses en semaines, comme le verrait un service en production."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd
from taxi_eta import data

from . import config


@lru_cache(maxsize=3)
def month(m: str) -> pd.DataFrame:
    df, _ = data.load_months([m])
    return df


def week_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Lundis des semaines entièrement comprises entre start et end (dimanche inclus)."""
    return list(pd.date_range(start, end - pd.Timedelta(days=6), freq="7D"))


def trips_between(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    months = pd.period_range(start, end - pd.Timedelta(seconds=1), freq="M").strftime("%Y-%m")
    df = pd.concat([month(m) for m in months], ignore_index=True)
    return df[(df["pickup_datetime"] >= start) & (df["pickup_datetime"] < end)].reset_index(drop=True)


def week(start: pd.Timestamp, sample: int | None = None) -> pd.DataFrame:
    """Échantillon fixe des courses d'une semaine (lundi 0 h → lundi suivant 0 h)."""
    df = trips_between(start, start + pd.Timedelta(days=7))
    n = sample if sample is not None else config.WEEK_SAMPLE
    if n and len(df) > n:
        df = df.sample(n=n, random_state=int(start.strftime("%Y%m%d")))
    return df.sort_values("pickup_datetime").reset_index(drop=True)


def reference() -> pd.DataFrame:
    df = month(config.REFERENCE_MONTH)
    return df.sample(n=config.REFERENCE_SAMPLE, random_state=0).sort_values("pickup_datetime").reset_index(drop=True)


def cbd_zones() -> list[int]:
    """Zones du péage urbain, déduites des données : toute course qui part de la zone de péage paie la redevance
    (colonne `cbd_congestion_fee`, publiée à partir de 2025). En mars 2025, la part des départs qui paient est
    d'au moins 95 % dans 38 zones de Manhattan, puis tombe à 61 % (Central Park) : le seuil de 90 % est sans
    ambiguïté."""
    path = config.REPORTS / "zones_peage.json"
    if path.exists():
        return json.loads(path.read_text())["zones"]
    raw = pd.read_parquet(data.month_path("2025-03"), columns=["PULocationID", "cbd_congestion_fee"])
    share = raw.assign(paye=raw["cbd_congestion_fee"] > 0).groupby("PULocationID")["paye"].agg(["mean", "size"])
    share = share[share["size"] >= 1000]
    zones = sorted(int(z) for z in share[share["mean"] >= 0.9].index if 1 <= z <= 263)
    gap = share[share["mean"] < 0.9]["mean"].max()
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"regle": "départs payant la redevance ≥ 90 % (mars 2025, zones ≥ 1 000 départs)",
                                "part_min_dans_le_peage": round(float(share.loc[zones, "mean"].min()), 3),
                                "part_max_hors_peage": round(float(gap), 3), "zones": zones},
                               ensure_ascii=False, indent=1))
    return zones
