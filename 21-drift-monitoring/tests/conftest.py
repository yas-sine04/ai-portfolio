"""Fixtures : ville miniature (6 zones, 4 mois simulés) ; rapports et registre dans un dossier temporaire."""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pytest  # noqa: E402
from _city import simulate_month, write_zones  # noqa: E402

MONTHS = ["2024-01", "2024-02", "2024-03", "2024-04"]


@pytest.fixture()
def city(tmp_path, monkeypatch):
    from model_ci import config as ci_config
    from taxi_eta import config as tconfig
    from taxi_eta import data

    from drift_monitor import config, windows

    raw = tmp_path / "raw"
    raw.mkdir()
    write_zones(raw)
    for i, m in enumerate(MONTHS):
        simulate_month(m, 6000, seed=i).to_parquet(raw / f"yellow_tripdata_{m}.parquet")
    monkeypatch.setattr(tconfig, "RAW", raw)
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(config, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "TRAIN_SAMPLE", 0)
    monkeypatch.setattr(config, "REFERENCE_SAMPLE", 2000)
    monkeypatch.setattr(config, "WEEK_SAMPLE", 0)
    monkeypatch.setattr(ci_config, "NUM_BOOST_ROUND", 80)
    monkeypatch.setattr(ci_config, "PARAMS", {**ci_config.PARAMS, "num_leaves": 15, "min_data_in_leaf": 20,
                                              "learning_rate": 0.1})
    (tmp_path / "reports").mkdir()
    data.zone_table.cache_clear()
    windows.month.cache_clear()
    yield tmp_path
    data.zone_table.cache_clear()
    windows.month.cache_clear()
