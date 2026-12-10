"""Références simples : ce qu'un service de VTC ferait sans apprentissage."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Tranches horaires (heure de prise en charge) : nuit, matin, journée, soir, fin de soirée.
_BUCKETS = np.array([0] * 6 + [1] * 4 + [2] * 6 + [3] * 4 + [4] * 4)


class GlobalMedian:
    name = "mediane-globale"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "GlobalMedian":
        self.value_ = float(np.median(y))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.value_)


class PairMedian:
    """Médiane historique par paire de zones (départ, arrivée), éventuellement par tranche horaire.

    Repli si la case a moins de `min_count` courses : paire seule, puis zone de départ, puis médiane globale.
    """

    def __init__(self, by_period: bool = False, min_count: int = 20):
        self.by_period = by_period
        self.min_count = min_count
        self.name = "mediane-paire-tranche" if by_period else "mediane-paire"

    @staticmethod
    def _keys(df: pd.DataFrame) -> pd.DataFrame:
        hours = pd.to_datetime(df["pickup_datetime"]).dt.hour.to_numpy()
        return pd.DataFrame({
            "pu": df["PULocationID"].to_numpy(), "do": df["DOLocationID"].to_numpy(),
            "period": _BUCKETS[hours] + 5 * (pd.to_datetime(df["pickup_datetime"]).dt.day_of_week.to_numpy() >= 5),
        })

    def _table(self, k: pd.DataFrame, y: np.ndarray, cols: list[str]) -> pd.Series:
        g = k[cols].assign(y=y).groupby(cols)["y"].agg(["median", "size"])
        return g.loc[g["size"] >= self.min_count, "median"]

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "PairMedian":
        k = self._keys(df)
        y = np.asarray(y, float)
        self.global_ = float(np.median(y))
        self.pu_ = self._table(k, y, ["pu"])
        self.pair_ = self._table(k, y, ["pu", "do"])
        self.cell_ = self._table(k, y, ["pu", "do", "period"]) if self.by_period else None
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        k = self._keys(df)
        pred = np.full(len(k), np.nan)
        levels = [(self.cell_, ["pu", "do", "period"])] if self.by_period else []
        levels += [(self.pair_, ["pu", "do"]), (self.pu_, ["pu"])]
        for table, cols in levels:
            missing = np.isnan(pred)
            if not missing.any():
                break
            idx = pd.MultiIndex.from_frame(k.loc[missing, cols]) if len(cols) > 1 else k.loc[missing, cols[0]]
            pred[missing] = table.reindex(idx).to_numpy()
        pred[np.isnan(pred)] = self.global_
        return pred
