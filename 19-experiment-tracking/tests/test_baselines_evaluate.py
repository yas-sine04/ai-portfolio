import numpy as np
import pandas as pd
import pytest

from taxi_eta import baselines, evaluate


def _trips(rows):
    return pd.DataFrame(rows, columns=["pickup_datetime", "PULocationID", "DOLocationID"])


def test_pair_median_with_fallbacks():
    train = _trips([("2024-01-02 10:00", 1, 2)] * 3 + [("2024-01-02 10:00", 1, 3)] * 3)
    y = np.array([10, 12, 14, 30, 30, 30], float)
    m = baselines.PairMedian(min_count=3).fit(train, y)
    test = _trips([("2024-02-01 10:00", 1, 2), ("2024-02-01 10:00", 1, 9), ("2024-02-01 10:00", 7, 7)])
    pred = m.predict(test)
    assert pred[0] == 12                   # médiane de la paire (1, 2)
    assert pred[1] == np.median(y)         # paire inconnue → zone de départ 1
    assert pred[2] == np.median(y)         # zone inconnue → médiane globale


def test_pair_median_by_period_uses_time_slot():
    rows = [("2024-01-02 08:00", 1, 2)] * 3 + [("2024-01-02 22:00", 1, 2)] * 3
    y = np.array([40, 40, 40, 10, 10, 10], float)
    m = baselines.PairMedian(by_period=True, min_count=3).fit(_trips(rows), y)
    pred = m.predict(_trips([("2024-02-06 08:30", 1, 2), ("2024-02-06 22:30", 1, 2), ("2024-02-10 08:30", 1, 2)]))
    assert pred[0] == 40 and pred[1] == 10
    assert pred[2] == 25                   # samedi matin : case vide → repli sur la paire


def test_metrics_and_bootstrap():
    y = np.array([10.0, 20, 30, 40])
    m = evaluate.metrics(y, y + 2)
    assert m["mae"] == 2 and m["biais"] == 2 and m["rmse"] == 2
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(30), 100)
    err = rng.exponential(3, 3000) + days * 0.01
    lo, hi = evaluate.bootstrap_mae(err, days)
    assert lo < err.mean() < hi


def test_paired_bootstrap_detects_clear_gain():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(28), 50)
    a = rng.exponential(3, len(days))
    res = evaluate.paired_bootstrap(a, a + 1.0, days)
    assert res["delta_mae"] == pytest.approx(-1.0)
    assert res["ic_haut"] < 0 and res["p_bootstrap"] < 0.01 and res["jours"] == 28
