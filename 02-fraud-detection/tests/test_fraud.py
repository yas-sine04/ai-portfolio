import numpy as np
import pandas as pd
import pytest

from fraud.costs import fraud_cost, optimal_threshold
from fraud.data import add_features, feature_columns, temporal_split
from fraud.metrics import bootstrap_ci, precision_at_recall, recall_at_alert_rate
from fraud.models import IsolationForestScorer, strategies


@pytest.fixture
def toy() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({f"V{i}": rng.normal(size=n) for i in range(1, 29)})
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = rng.exponential(80, n).round(2)
    df["Class"] = (df["V14"] < -2.3).astype(int)  # ~1 % de positifs, signal appris facilement
    return df


def test_features_are_causal_and_bounded(toy):
    df = add_features(toy)
    assert df["hour"].between(0, 23).all()
    assert np.allclose(df["hour_sin"] ** 2 + df["hour_cos"] ** 2, 1)
    feats = feature_columns(df)
    assert "Class" not in feats and "Time" not in feats


def test_temporal_split_has_no_overlap(toy):
    tr, va, te = temporal_split(add_features(toy))
    assert tr["Time"].max() <= va["Time"].min() <= va["Time"].max() <= te["Time"].min()
    assert len(tr) + len(va) + len(te) == len(toy)


def test_temporal_split_rejects_unsorted(toy):
    with pytest.raises(ValueError):
        temporal_split(toy.sample(frac=1, random_state=0))


def test_fraud_cost():
    y = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 1, 0])
    amount = np.array([100.0, 50.0, 10.0, 10.0])
    # 2 alertes * 5 € + fraude manquée 50 € + 15 € de frais
    assert fraud_cost(y, pred, amount, review_cost=5, chargeback_fee=15) == 75.0


def test_optimal_threshold_beats_extremes():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.01).astype(int)
    proba = np.clip(y * 0.7 + rng.random(5000) * 0.4, 0, 1)
    amount = rng.exponential(100, 5000)
    thr, cost, _, _ = optimal_threshold(y, proba, amount)
    assert cost <= fraud_cost(y, np.zeros(5000), amount)
    assert cost <= fraud_cost(y, np.ones(5000), amount)


def test_ranking_metrics():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert recall_at_alert_rate(y, proba, 0.4) == 1.0
    assert precision_at_recall(y, proba, 1.0) == 1.0
    lo, hi = bootstrap_ci(y, proba, n=50)
    assert 0 <= lo <= hi <= 1


def test_all_strategies_fit_and_rank(toy):
    df = add_features(toy)
    feats = feature_columns(df)
    tr, _, te = temporal_split(df, 0.7, 0.0)
    models = {"iforest": IsolationForestScorer()} | strategies(pos_weight=99.0)
    for name, m in models.items():
        p = m.fit(tr[feats], tr["Class"]).predict_proba(te[feats])[:, 1]
        assert p.shape == (len(te),) and np.all((p >= 0) & (p <= 1)), name
