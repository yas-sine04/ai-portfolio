"""Chargement et nettoyage des courses, géométrie des zones."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

RAW_COLUMNS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID",
               "passenger_count", "trip_distance"]


def month_path(month: str, raw: Path | None = None) -> Path:
    return (raw or config.RAW) / f"yellow_tripdata_{month}.parquet"


def clean(df: pd.DataFrame, month: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Garde les courses exploitables et compte chaque motif d'exclusion (dans l'ordre)."""
    counts = {"brut": len(df)}
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthBegin(1)
    df = df[(df.tpep_pickup_datetime >= start) & (df.tpep_pickup_datetime < end)]
    counts["hors_du_mois"] = counts["brut"] - len(df)
    n = len(df)
    df = df[df.PULocationID.isin(config.KNOWN_ZONES) & df.DOLocationID.isin(config.KNOWN_ZONES)]
    counts["zone_inconnue"] = n - len(df)
    n = len(df)
    minutes = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    keep = minutes.between(config.MIN_MINUTES, config.MAX_MINUTES)
    df = df[keep].assign(duration_min=minutes[keep])
    counts["duree_hors_1_120_min"] = n - len(df)
    counts["gardees"] = len(df)
    df = df.rename(columns={"tpep_pickup_datetime": "pickup_datetime"})
    cols = ["pickup_datetime", "PULocationID", "DOLocationID", "passenger_count", "trip_distance",
            "duration_min"]
    return df[cols].reset_index(drop=True), counts


def load_months(months: list[str], raw: Path | None = None) -> tuple[pd.DataFrame, dict[str, dict]]:
    frames, report = [], {}
    for m in months:
        df = pd.read_parquet(month_path(m, raw), columns=RAW_COLUMNS)
        df, counts = clean(df, m)
        frames.append(df)
        report[m] = counts
    return pd.concat(frames, ignore_index=True), report


@lru_cache(maxsize=4)
def zone_table(raw: str | None = None) -> pd.DataFrame:
    """Centroïde (km), taille (racine de la surface, km), arrondissement et aéroport, par zone."""
    import shapefile
    from shapely.geometry import shape

    base = Path(raw) if raw else config.RAW
    reader = shapefile.Reader(str(base / "zones" / "taxi_zones" / "taxi_zones"))
    rows = {}
    for sr in reader.shapeRecords():
        rec = sr.record.as_dict()
        geom = shape(sr.shape.__geo_interface__)
        loc = int(rec["LocationID"])
        if loc in rows:   # quelques zones sont découpées en plusieurs enregistrements
            continue
        rows[loc] = {
            "x_km": geom.centroid.x * config.FEET_TO_KM,
            "y_km": geom.centroid.y * config.FEET_TO_KM,
            "size_km": float(np.sqrt(geom.area)) * config.FEET_TO_KM,
            "borough": rec["borough"],
            "airport": int(rec["zone"] in {"JFK Airport", "LaGuardia Airport", "Newark Airport"}),
        }
    table = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    table.index.name = "LocationID"
    return table
