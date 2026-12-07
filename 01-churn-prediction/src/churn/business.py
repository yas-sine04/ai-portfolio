"""Traduction des prédictions en valeur business et choix du seuil."""
from __future__ import annotations

import numpy as np

from .config import CUSTOMER_VALUE_MONTHS, RETENTION_OFFER_COST, RETENTION_SUCCESS_RATE


def campaign_profit(
    y_true: np.ndarray, y_pred: np.ndarray, monthly_charges: np.ndarray,
    offer_cost: float = RETENTION_OFFER_COST,
    success_rate: float = RETENTION_SUCCESS_RATE,
    value_months: int = CUSTOMER_VALUE_MONTHS,
) -> float:
    """Profit net d'une campagne qui contacte les clients prédits churners.

    - Chaque client contacté coûte `offer_cost`.
    - Un vrai churner contacté est retenu avec probabilité `success_rate`,
      ce qui sauve `value_months` mois de facture.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred).astype(bool)
    saved_value = (y_true[y_pred] == 1) * monthly_charges[y_pred] * value_months * success_rate
    return float(saved_value.sum() - offer_cost * y_pred.sum())


def best_threshold(
    y_true: np.ndarray, proba: np.ndarray, monthly_charges: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Seuil qui maximise le profit. Retourne (seuil, profit, grille, profits)."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    profits = np.array([campaign_profit(y_true, proba >= t, monthly_charges) for t in grid])
    i = int(profits.argmax())
    return round(float(grid[i]), 4), float(profits[i]), grid, profits
