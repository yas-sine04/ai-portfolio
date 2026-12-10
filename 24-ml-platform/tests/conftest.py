"""Fixtures : ville miniature (6 zones, 4 mois), stockage et registre MLflow dans un dossier temporaire."""
from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pytest  # noqa: E402
from _city import simulate_month, slow_down, write_zones  # noqa: E402

MONTHS = ["2024-01", "2024-02", "2024-03", "2024-04"]


def make_source(path, slow: dict[str, float] | None = None):
    path.mkdir(parents=True, exist_ok=True)
    write_zones(path)
    for i, m in enumerate(MONTHS):
        df = simulate_month(m, 6000, seed=i)
        if slow and m in slow:
            df = slow_down(df, slow[m])
        df.to_parquet(path / f"yellow_tripdata_{m}.parquet")
    return path


@pytest.fixture()
def platform(tmp_path, monkeypatch):
    """Plateforme locale : lac et événements en fichiers, registre SQLite, petit modèle (tests rapides)."""
    from model_ci import config as ci_config
    from taxi_eta import config as tconfig
    from taxi_eta import data

    from mlplatform import config, ingest

    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(tconfig, "RAW", tmp_path / "cache")
    monkeypatch.setattr(config, "LAKE_URI", f"file://{tmp_path / 'lac'}")
    monkeypatch.setattr(config, "EVENTS_URI", f"file://{tmp_path / 'evenements'}")
    monkeypatch.setattr(config, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path / "art")
    monkeypatch.setattr(config, "TRAIN_SAMPLE", 0)
    monkeypatch.setattr(config, "MIN_EVAL_EVENTS", 500)
    monkeypatch.setattr(config, "GATE", {**config.GATE, "n_bootstrap": 300})
    monkeypatch.setattr(ci_config, "NUM_BOOST_ROUND", 150)
    monkeypatch.setattr(ci_config, "PARAMS", {**ci_config.PARAMS, "num_leaves": 15, "min_data_in_leaf": 20,
                                              "learning_rate": 0.1})
    monkeypatch.setattr(ingest, "SOURCE", make_source(tmp_path / "source", slow={"2024-03": 1.15,
                                                                                    "2024-04": 1.15}))
    data.zone_table.cache_clear()
    yield tmp_path
    data.zone_table.cache_clear()
