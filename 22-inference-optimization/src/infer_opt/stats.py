"""Intervalles et tests appariés pour comparer des variantes sur les mêmes critiques."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def bootstrap_accuracy(correct: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), (n, len(correct)))
    acc = correct[idx].mean(axis=1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def paired_difference(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Exactitude(a) − exactitude(b) sur les mêmes exemples : IC par bootstrap apparié, test exact de McNemar."""
    a, b = a.astype(bool), b.astype(bool)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    diff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"difference": float(a.mean() - b.mean()), "ic_bas": float(np.percentile(diff, 2.5)),
            "ic_haut": float(np.percentile(diff, 97.5)), "seul_a_juste": only_a, "seul_b_juste": only_b,
            "p_mcnemar": float(p)}
