"""Métriques et intervalles de confiance par bootstrap de jours.

Les courses d'un même jour partagent la météo, le trafic et les événements : elles ne sont pas
indépendantes. On rééchantillonne donc des jours entiers, pas des courses, pour des intervalles honnêtes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "medae": float(np.median(np.abs(err))),
        "r2": 1.0 - ss_res / ss_tot,
        "biais": float(np.mean(err)),
    }


def _day_sums(abs_err: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes, uniq = pd.factorize(days, sort=True)
    sums = np.bincount(codes, weights=abs_err)
    counts = np.bincount(codes).astype(float)
    return uniq, sums, counts


def bootstrap_mae(abs_err: np.ndarray, days: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """IC 95 % de la MAE par bootstrap de jours (MAE pondérée par le nombre de courses du jour)."""
    _, sums, counts = _day_sums(np.asarray(abs_err, float), np.asarray(days))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    maes = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(maes, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap(abs_err_a: np.ndarray, abs_err_b: np.ndarray, days: np.ndarray, n_boot: int = 2000,
                     seed: int = 0) -> dict[str, float]:
    """Différence de MAE (a − b) avec les mêmes jours rééchantillonnés pour les deux systèmes."""
    days = np.asarray(days)
    _, sa, counts = _day_sums(np.asarray(abs_err_a, float), days)
    _, sb, _ = _day_sums(np.asarray(abs_err_b, float), days)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sa), size=(n_boot, len(sa)))
    n = counts[idx].sum(1)
    diffs = sa[idx].sum(1) / n - sb[idx].sum(1) / n
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    delta = float(sa.sum() / counts.sum() - sb.sum() / counts.sum())
    # part des rééchantillonnages où le signe s'inverse (approximation d'une p-valeur bilatérale)
    p = float(min(1.0, 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())))
    return {"delta_mae": delta, "ic_bas": float(lo), "ic_haut": float(hi), "p_bootstrap": p,
            "jours": int(len(sa))}
