"""Modèles : baselines, lissage exponentiel (ETS) par série, LightGBM global (+ quantiles)."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import HORIZON, RANDOM_STATE, SEASON


def seasonal_naive(history: pd.Series, horizon: int = HORIZON, season: int = SEASON) -> np.ndarray:
    """Répète la dernière semaine observée."""
    last = history.to_numpy()[-season:]
    return np.tile(last, horizon // season + 1)[:horizon]


def moving_average_dow(history: pd.Series, horizon: int = HORIZON, weeks: int = 4) -> np.ndarray:
    """Moyenne des `weeks` derniers mêmes jours de semaine : baseline souvent dure à battre."""
    h = history.to_numpy()[-weeks * SEASON:].reshape(weeks, SEASON).mean(axis=0)
    return np.tile(h, horizon // SEASON + 1)[:horizon]


def ets(history: pd.Series, horizon: int = HORIZON, train_days: int = 730) -> np.ndarray:
    """Holt-Winters amorti, saisonnalité hebdomadaire additive sur log1p (gère les zéros de Noël)."""
    y = np.log1p(history.to_numpy()[-train_days:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=SEASON, initialization_method="estimated").fit()
    return np.clip(np.expm1(fit.forecast(horizon)), 0, None)


LGB_PARAMS = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  seed=RANDOM_STATE, num_threads=4)


class GlobalLGBM:
    """Un seul modèle pour les 70 séries (apprend des motifs partagés entre magasins et rayons).

    Cible : log1p(units). Trois modèles : point (L2) et quantiles 10 % / 90 % pour l'intervalle.
    """

    def __init__(self, n_rounds: int = 800, quantiles: tuple[float, float] = (0.1, 0.9)):
        self.n_rounds, self.quantiles = n_rounds, quantiles

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GlobalLGBM":
        self.features_ = list(X.columns)
        ds = lgb.Dataset(X, y, free_raw_data=False)
        self.point_ = lgb.train({**LGB_PARAMS, "objective": "regression"}, ds, self.n_rounds)
        self.q_ = [lgb.train({**LGB_PARAMS, "objective": "quantile", "alpha": a}, ds, self.n_rounds // 2)
                   for a in self.quantiles]
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.features_]
        out = pd.DataFrame({"pred": self.point_.predict(X)}, index=X.index)
        out["lo"], out["hi"] = (q.predict(X) for q in self.q_)
        out = np.clip(np.expm1(out), 0, None)
        # Les quantiles sont appris indépendamment : on garantit lo <= pred <= hi
        out["lo"] = np.minimum(out["lo"], out["pred"])
        out["hi"] = np.maximum(out["hi"], out["pred"])
        return out

    def importance(self) -> pd.Series:
        return pd.Series(self.point_.feature_importance("gain"), index=self.features_).sort_values()
