import lightgbm as lgb
import numpy as np
import pandas as pd

from drift_monitor import config, model, policies


def test_retrained_model_cache_roundtrip(tmp_path, monkeypatch):
    """Un modèle réentraîné relu depuis le disque prédit exactement pareil (reprise d'une simulation)."""
    monkeypatch.setattr(config, "WORK", tmp_path)
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    booster = lgb.train({"objective": "l2", "verbose": -1, "num_threads": 1},
                        lgb.Dataset(X, X["a"] * 2 + rng.normal(size=500)), num_boost_round=20)
    ref = pd.DataFrame({"heure": [8.5, 17.25], "zone_depart": ["132", "1"], "prediction": [12.0, 30.5]})
    path = policies.cache_dir() / "2024-01-01_2024-03-01"
    policies.save(path, model.Predictor(booster, ["a", "b"], True, label="essai"), ref, 12.3)
    assert path.exists() and not path.with_name(path.name + ".partiel").exists()

    m, ref2, dt = policies.load(path)
    assert (m.columns, m.log_target, m.label, dt) == (["a", "b"], True, "essai", 12.3)
    np.testing.assert_array_equal(m.booster.predict(X), booster.predict(X))
    pd.testing.assert_frame_equal(ref2, ref)
