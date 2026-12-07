"""Préprocessing : un ColumnTransformer qui fait partie du pipeline sérialisé."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "monthly_charges", "total_charges", "n_services", "avg_monthly_spend"]
BINARY_NUM = ["is_month_to_month", "auto_payment"]


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in NUMERIC + BINARY_NUM]


def build_preprocessor(X: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC),
            ("bin", "passthrough", BINARY_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
             categorical_columns(X)),
        ],
        verbose_feature_names_out=False,
    )
