"""Ville miniature synthétique : 6 zones carrées (vrai shapefile) et trois mois de courses simulées."""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np
import pandas as pd
import pytest
import shapefile

ZONES = [  # (LocationID, zone, borough, x0 en pieds, y0 en pieds)
    (1, "Newark Airport", "EWR", 0, 0),
    (2, "Midtown", "Manhattan", 10000, 0),
    (3, "Harlem", "Manhattan", 20000, 0),
    (4, "Astoria", "Queens", 0, 10000),
    (5, "Williamsburg", "Brooklyn", 10000, 10000),
    (6, "Riverdale", "Bronx", 20000, 10000),
]
SIDE = 5000


def write_zones(raw) -> None:
    path = raw / "zones" / "taxi_zones"
    path.mkdir(parents=True)
    w = shapefile.Writer(str(path / "taxi_zones"), shapeType=shapefile.POLYGON)
    for name, kind, size in [("OBJECTID", "N", 9), ("zone", "C", 80), ("LocationID", "N", 9), ("borough", "C", 80)]:
        w.field(name, kind, size=size)
    for loc, zone, borough, x, y in ZONES:
        w.poly([[(x, y), (x, y + SIDE), (x + SIDE, y + SIDE), (x + SIDE, y), (x, y)]])
        w.record(loc, zone, loc, borough)
    w.close()


def simulate_month(month: str, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{month}-01")
    days = (start + pd.offsets.MonthBegin(1) - start).days
    pickup = start + pd.to_timedelta(rng.uniform(0, days * 86400, n), unit="s")
    pu, do = rng.integers(1, 7, n), rng.integers(1, 7, n)
    xy = {z[0]: (z[3] + SIDE / 2, z[4] + SIDE / 2) for z in ZONES}
    dist_km = np.array([np.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1]) for a, b in zip(pu, do)]) * 0.0003048
    rush = np.isin(pickup.hour, [8, 9, 17, 18]).astype(float)
    minutes = 3 + 2.5 * dist_km * (1 + 0.6 * rush) + rng.gamma(2.0, 1.0, n)
    df = pd.DataFrame({
        "tpep_pickup_datetime": pickup.astype("datetime64[us]"),
        "tpep_dropoff_datetime": (pickup + pd.to_timedelta(minutes, unit="m")).astype("datetime64[us]"),
        "PULocationID": pu.astype("int32"), "DOLocationID": do.astype("int32"),
        "passenger_count": rng.integers(1, 4, n).astype(float), "trip_distance": dist_km / 1.6,
    })
    # quelques lignes à exclure : zone inconnue, durée négative, course hors du mois
    df.loc[0, "PULocationID"] = 264
    df.loc[1, "tpep_dropoff_datetime"] = df.loc[1, "tpep_pickup_datetime"] - pd.Timedelta(minutes=5)
    df.loc[2, "tpep_pickup_datetime"] = start - pd.Timedelta(days=3)
    return df


@pytest.fixture()
def raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_zones(raw)
    for i, m in enumerate(["2024-01", "2024-02", "2024-03"]):
        simulate_month(m, 6000, seed=i).to_parquet(raw / f"yellow_tripdata_{m}.parquet")
    return raw


@pytest.fixture()
def project(raw, tmp_path, monkeypatch):
    """Redirige données, rapports et suivi MLflow vers un dossier temporaire."""
    from taxi_eta import config, data, train

    monkeypatch.setattr(config, "RAW", raw)
    reports = tmp_path / "reports"
    monkeypatch.setattr(config, "REPORTS", reports)
    monkeypatch.setattr(config, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path / "mlartifacts")
    monkeypatch.setattr(train, "SELECTION", reports / "selection.json")
    monkeypatch.setattr(train, "METRICS_DEV", reports / "metrics_dev.json")
    monkeypatch.setattr(train, "METRICS_TEST", reports / "metrics_test.json")
    monkeypatch.setattr(train, "N_TRIALS", 2)
    monkeypatch.setattr(train, "TUNE_TRAIN_ROWS", 2000)
    monkeypatch.setattr(train, "TUNE_VAL_ROWS", 1000)
    data.zone_table.cache_clear()
    yield tmp_path
    data.zone_table.cache_clear()
