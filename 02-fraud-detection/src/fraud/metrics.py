"""Métriques adaptées aux classes rares."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def recall_at_alert_rate(y_true, proba, rate: float) -> float:
    """Part des fraudes captées si l'équipe ne peut examiner que `rate` des transactions."""
    y_true = np.asarray(y_true)
    k = max(1, int(round(len(proba) * rate)))
    top = np.argsort(-proba)[:k]
    return float(y_true[top].sum() / max(1, y_true.sum()))


def precision_at_recall(y_true, proba, target_recall: float) -> float:
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ok = rec >= target_recall
    return float(prec[ok].max()) if ok.any() else 0.0


def bootstrap_ci(y_true, proba, metric=average_precision_score, n: int = 1000, seed: int = 0):
    """Intervalle de confiance à 95 % par bootstrap (utile avec ~100 fraudes en test)."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        scores.append(metric(y_true[idx], proba[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def summary(y_true, proba) -> dict:
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision_at_80_recall": precision_at_recall(y_true, proba, 0.8),
        "recall_at_0.1pct_alerts": recall_at_alert_rate(y_true, proba, 0.001),
        "recall_at_0.5pct_alerts": recall_at_alert_rate(y_true, proba, 0.005),
    }
