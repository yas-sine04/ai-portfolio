"""Fonction de coût métier et choix du seuil."""
from __future__ import annotations

import numpy as np

from .config import CHARGEBACK_FEE, REVIEW_COST


def fraud_cost(y_true, y_pred, amount, review_cost: float = REVIEW_COST,
               chargeback_fee: float = CHARGEBACK_FEE) -> float:
    """Coût total (€) : alertes examinées + fraudes manquées (montant + frais)."""
    y_true, y_pred, amount = np.asarray(y_true), np.asarray(y_pred).astype(bool), np.asarray(amount)
    missed = (y_true == 1) & ~y_pred
    return float(y_pred.sum() * review_cost + (amount[missed] + chargeback_fee).sum())


def optimal_threshold(y_true, proba, amount, grid: np.ndarray | None = None):
    """Seuil minimisant le coût. Grille log pour bien couvrir les petites probabilités."""
    grid = np.unique(np.concatenate([np.logspace(-4, 0, 200)[:-1], [0.5]])) if grid is None else grid
    costs = np.array([fraud_cost(y_true, proba >= t, amount) for t in grid])
    i = int(costs.argmin())
    return float(grid[i]), float(costs[i]), grid, costs
