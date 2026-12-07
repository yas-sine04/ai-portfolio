import numpy as np

from churn.business import best_threshold, campaign_profit


def test_campaign_profit_manual():
    y = np.array([1, 0, 1, 0])
    pred = np.array([1, 1, 0, 0])
    mc = np.array([100.0, 50.0, 80.0, 20.0])
    # 2 contactés -> coût 200 ; 1 vrai churner (100 $/mois * 12 * 0.35 = 420)
    assert np.isclose(campaign_profit(y, pred, mc, offer_cost=100, success_rate=0.35, value_months=12), 220.0)


def test_contact_nobody_is_zero():
    y = np.array([1, 0])
    assert campaign_profit(y, np.zeros(2), np.array([10.0, 10.0])) == 0.0


def test_best_threshold_prefers_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    proba = np.concatenate([np.full(50, 0.1), np.full(50, 0.9)])
    mc = np.full(100, 100.0)
    t, profit, _, _ = best_threshold(y, proba, mc)
    assert 0.1 < t <= 0.9
    assert np.isclose(profit, 50 * (100 * 12 * 0.35 - 100))
