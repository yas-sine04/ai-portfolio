import numpy as np
import pandas as pd

from model_ci import datacheck


def _validate(raw, path, month="2024-02"):
    return datacheck.validate(path, month, raw / "yellow_tripdata_2024-01.parquet", "2024-01")


def test_healthy_month_passes(raw):
    r = _validate(raw, raw / "yellow_tripdata_2024-02.parquet")
    assert r["ok"], [c for c in r["controles"] if not c["ok"]]


def test_vendor_bug_on_dropoff_times_is_caught(raw, tmp_path):
    df = pd.read_parquet(raw / "yellow_tripdata_2024-02.parquet")
    bad = df.sample(frac=0.3, random_state=0).index
    df.loc[bad, "tpep_dropoff_datetime"] = df.loc[bad, "tpep_pickup_datetime"]   # durée nulle pour 30 % des courses
    path = tmp_path / "corrompu.parquet"
    df.to_parquet(path)
    r = _validate(raw, path)
    failed = {c["controle"] for c in r["controles"] if not c["ok"]}
    assert not r["ok"] and "part des durées entre 1 et 120 min" in failed


def test_renamed_column_stops_before_reading(raw, tmp_path):
    df = pd.read_parquet(raw / "yellow_tripdata_2024-02.parquet").rename(columns={"PULocationID": "pulocationid"})
    path = tmp_path / "renomme.parquet"
    df.to_parquet(path)
    r = _validate(raw, path)
    assert not r["ok"]
    assert r["controles"][0]["valeur"] == "PULocationID" and len(r["controles"]) == 1


def test_wrong_type_is_caught(raw, tmp_path):
    df = pd.read_parquet(raw / "yellow_tripdata_2024-02.parquet")
    df["PULocationID"] = df["PULocationID"].astype(str)
    path = tmp_path / "type.parquet"
    df.to_parquet(path)
    r = _validate(raw, path)
    assert not r["ok"] and r["controles"][1]["valeur"] == "PULocationID"


def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(20, 5, 10000)
    bins = np.arange(0, 125, 5)
    assert datacheck.psi(a, a, bins) == 0
    assert datacheck.psi(a, a + 15, bins) > 1


def test_shifted_zone_ids_are_caught_by_zone_psi(raw, tmp_path):
    df = pd.read_parquet(raw / "yellow_tripdata_2024-02.parquet")
    df["PULocationID"] = df["PULocationID"] % 263 + 1          # identifiants décalés : tous restent valides
    df["DOLocationID"] = df["DOLocationID"] % 263 + 1
    path = tmp_path / "zones.parquet"
    df.to_parquet(path)
    r = _validate(raw, path)
    failed = {c["controle"] for c in r["controles"] if not c["ok"]}
    assert failed == {"PSI de la zone de départ", "PSI de la zone d'arrivée"}
