"""Fixtures : ville miniature (6 zones, 4 mois simulés), suivi MLflow et sorties dans un dossier temporaire."""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.pop("GITHUB_STEP_SUMMARY", None)   # en CI, les rapports des tests n'ont rien à faire dans le résumé du run

import pytest  # noqa: E402
from _city import simulate_month, write_zones  # noqa: E402

MONTHS = ["2024-01", "2024-02", "2024-03", "2024-04"]


@pytest.fixture()
def raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_zones(raw)
    for i, m in enumerate(MONTHS):
        simulate_month(m, 6000, seed=i).to_parquet(raw / f"yellow_tripdata_{m}.parquet")
    return raw


@pytest.fixture()
def ci(raw, tmp_path, monkeypatch):
    from taxi_eta import config as tconfig
    from taxi_eta import data

    from model_ci import config

    monkeypatch.setattr(tconfig, "RAW", raw)
    monkeypatch.setattr(config, "OUT", tmp_path / "out")
    monkeypatch.setattr(config, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path / "art")
    monkeypatch.setattr(config, "TRAIN_SAMPLE", 0)
    monkeypatch.setattr(config, "GATE_SAMPLE", 0)
    monkeypatch.setattr(config, "NUM_BOOST_ROUND", 150)
    monkeypatch.setattr(config, "PARAMS", {**config.PARAMS, "num_leaves": 15, "min_data_in_leaf": 20,
                                           "learning_rate": 0.1})
    data.zone_table.cache_clear()
    yield tmp_path
    data.zone_table.cache_clear()
