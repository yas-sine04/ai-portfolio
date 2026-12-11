import numpy as np

from infer_opt import stats


def test_paired_difference_counts_discordant_pairs():
    a = np.array([1, 1, 1, 0, 1, 1, 0, 1] * 50, dtype=bool)
    b = np.array([1, 0, 1, 0, 1, 1, 1, 1] * 50, dtype=bool)
    out = stats.paired_difference(a, b, n=500)
    assert out["seul_a_juste"] == 50 and out["seul_b_juste"] == 50
    assert out["difference"] == 0 and out["p_mcnemar"] == 1.0
    assert out["ic_bas"] < 0 < out["ic_haut"]


def test_identical_predictions_have_zero_width_interval():
    a = np.ones(100, dtype=bool)
    out = stats.paired_difference(a, a, n=200)
    assert out["ic_bas"] == out["ic_haut"] == 0 and out["p_mcnemar"] == 1.0


def test_bootstrap_accuracy_brackets_the_mean():
    c = np.r_[np.ones(900), np.zeros(100)].astype(bool)
    lo, hi = stats.bootstrap_accuracy(c, n=500)
    assert lo < 0.9 < hi and hi - lo < 0.05
