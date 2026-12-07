"""Test d'intégration : le pipeline complet s'entraîne et prédit sur des données brutes."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn.data import add_features, clean, split_xy
from churn.features import build_preprocessor


def test_pipeline_fit_predict(raw_sample):
    df = add_features(clean(pd.concat([raw_sample] * 10, ignore_index=True).assign(
        customerID=lambda d: [f"C{i}" for i in range(len(d))])))
    X, y = split_xy(df)
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", LogisticRegression(max_iter=500))])
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_unknown_category_does_not_crash(raw_sample):
    df = add_features(clean(pd.concat([raw_sample] * 4, ignore_index=True).assign(
        customerID=lambda d: [f"C{i}" for i in range(len(d))])))
    X, y = split_xy(df)
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", LogisticRegression(max_iter=500))]).fit(X, y)
    X_new = X.head(1).copy()
    X_new["payment_method"] = "Crypto"
    assert pipe.predict_proba(X_new).shape == (1, 2)
