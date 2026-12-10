"""Modèles appris : régression ridge et LightGBM, avec transformation éventuelle de la cible."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import features

# Objectif LightGBM → (objectif natif, cible en log ?)
OBJECTIVES = {"l2": ("regression", False), "l2_log": ("regression", True), "l1": ("regression_l1", False),
              "huber": ("huber", False)}


def ridge_pipeline(alpha: float = 1.0):
    onehot = ["PULocationID", "DOLocationID", "hour", "dow"]
    numeric = ["dist_km", "dx_km", "dy_km", "same_zone", "pu_airport", "do_airport", "weekend", "holiday"]
    ct = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), onehot),
        ("num", StandardScaler(), numeric),
    ])
    return make_pipeline(ct, Ridge(alpha=alpha)), onehot + numeric


class LogTarget:
    """Ridge sur log(durée) : les durées sont asymétriques, le log stabilise la variance."""

    def __init__(self, alpha: float = 1.0):
        self.pipe, self.columns = ridge_pipeline(alpha)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogTarget":
        self.pipe.fit(X[self.columns], np.log(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.pipe.predict(X[self.columns]))


def lgb_params(objective: str, **overrides) -> tuple[dict, bool]:
    native, log_target = OBJECTIVES[objective]
    params = {"objective": native, "metric": "l1", "learning_rate": 0.1, "num_leaves": 31,
              "min_data_in_leaf": 20, "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
              "lambda_l2": 0.0, "max_cat_to_onehot": 4, "cat_smooth": 10.0, "verbose": -1,
              "num_threads": 4, "seed": 0, "deterministic": True, "force_row_wise": True}
    params.update(overrides)
    return params, log_target


def _l1_minutes(log_target: bool):
    """Métrique d'arrêt anticipé en minutes, quelle que soit la transformation de la cible."""
    def feval(preds, data):
        y = data.get_label()
        if log_target:
            preds, y = np.exp(preds), np.exp(y)
        return "mae_minutes", float(np.mean(np.abs(preds - y))), False
    return feval


def fit_lgb(X: pd.DataFrame, y: np.ndarray, cols: list[str], objective: str = "l2", params: dict | None = None,
            num_boost_round: int = 2000, X_val: pd.DataFrame | None = None, y_val: np.ndarray | None = None,
            early_stopping: int = 50) -> tuple[lgb.Booster, bool]:
    p, log_target = lgb_params(objective, **(params or {}))
    p["metric"] = "None"
    cats = [c for c in cols if c in features.CATEGORICAL]
    tf = np.log if log_target else (lambda v: v)
    dtrain = lgb.Dataset(X[cols], tf(np.asarray(y, float)), categorical_feature=cats, free_raw_data=True)
    callbacks, valid = [], []
    if X_val is not None:
        valid = [lgb.Dataset(X_val[cols], tf(np.asarray(y_val, float)), reference=dtrain, categorical_feature=cats)]
        callbacks = [lgb.early_stopping(early_stopping, verbose=False)]
    booster = lgb.train(p, dtrain, num_boost_round=num_boost_round, valid_sets=valid, feval=_l1_minutes(log_target),
                        callbacks=callbacks)
    return booster, log_target


def predict_lgb(booster: lgb.Booster, log_target: bool, X: pd.DataFrame) -> np.ndarray:
    raw = booster.predict(X[booster.feature_name()], num_iteration=booster.best_iteration or None)
    return np.exp(raw) if log_target else raw
