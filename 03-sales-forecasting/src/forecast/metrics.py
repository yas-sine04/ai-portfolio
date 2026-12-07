"""Métriques de prévision."""
from __future__ import annotations

import numpy as np


def wape(y, f) -> float:
    """Weighted Absolute Percentage Error : Σ|y - f| / Σ y. Standard en retail (robuste aux zéros)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / np.abs(y).sum())


def bias(y, f) -> float:
    """> 0 : sur-prévision (surstock), < 0 : sous-prévision (ruptures)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / y.sum())


def rmsse(y, f, history, season: int = 1) -> float:
    """Root Mean Squared Scaled Error (métrique de la compétition M5) : < 1 bat le naïf in-sample."""
    y, f, h = (np.asarray(a, float) for a in (y, f, history))
    scale = np.mean((h[season:] - h[:-season]) ** 2)
    return float(np.sqrt(np.mean((y - f) ** 2) / scale)) if scale > 0 else float("nan")


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(((y >= lo) & (y <= hi)).mean())
