import math

import pytest

from ppe.compliance import Box
from ppe.metrics import APEvaluator, ap_from_matches, iou, match_image


def B(c, x1, y1, x2, y2, conf=1.0):
    return Box(c, conf, x1, y1, x2, y2)


def test_iou():
    assert iou(B(0, 0, 0, 10, 10), B(0, 0, 0, 10, 10)) == 1
    assert iou(B(0, 0, 0, 10, 10), B(0, 5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou(B(0, 0, 0, 1, 1), B(0, 5, 5, 6, 6)) == 0


def test_perfect_and_empty():
    g = [B(0, 0, 0, 10, 10), B(0, 20, 20, 30, 30)]
    assert ap_from_matches(match_image(g, g, 0)[0], 2) == pytest.approx(1.0)
    assert ap_from_matches([], 2) == 0.0
    assert math.isnan(ap_from_matches([], 0))


def test_duplicate_is_false_positive_and_order_matters():
    g = [B(0, 0, 0, 10, 10)]
    p = [B(0, 0, 0, 10, 10, 0.9), B(0, 1, 1, 10, 10, 0.8)]
    m, n = match_image(p, g, 0)
    assert m == [(0.9, 1), (0.8, 0)] and n == 1
    assert ap_from_matches(m, n) == pytest.approx(1.0)        # le doublon arrive après tout le rappel
    m2 = [(0.9, 0), (0.8, 1)]                                   # faux positif mieux classé
    assert ap_from_matches(m2, 1) == pytest.approx(0.5)


def test_bootstrap_shapes():
    gts = [[B(0, 0, 0, 10, 10)], [B(0, 0, 0, 10, 10)], [B(1, 0, 0, 5, 5)]]
    preds = [[B(0, 0, 0, 10, 10, .9)], [B(0, 50, 50, 60, 60, .8)], [B(1, 0, 0, 5, 5, .7)]]
    ev = APEvaluator(preds, gts, [0, 1])
    a = ev.ap()
    assert a[1] == pytest.approx(1.0) and 0 < a[0] < 1
    ci = ev.bootstrap(50)
    assert set(ci["par_classe"]) == {0, 1} and ci["moyenne"][0] <= ci["moyenne"][1]


def test_paired_bootstrap_detects_better_model():
    from ppe.metrics import paired_bootstrap
    gts = [[B(0, 0, 0, 10, 10)] for _ in range(20)]
    good = [[B(0, 0, 0, 10, 10, 0.9)] for _ in range(20)]
    bad = [[B(0, 50, 50, 60, 60, 0.9)] if i % 2 else [B(0, 0, 0, 10, 10, 0.9)] for i in range(20)]
    r = paired_bootstrap(APEvaluator(good, gts, [0]), APEvaluator(bad, gts, [0]), n_boot=200)
    assert r["difference"] > 0.4 and r["ic95"][0] > 0 and r["p_bootstrap"] < 0.05
    same = paired_bootstrap(APEvaluator(good, gts, [0]), APEvaluator(good, gts, [0]), n_boot=50)
    assert same["difference"] == 0 and same["p_bootstrap"] == 1.0
