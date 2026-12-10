"""Modèle MLflow autonome : il reçoit la commande brute et calcule lui-même ses variables.

Le modèle enregistré embarque le booster LightGBM, la table des zones et le code de ce paquet
(`code_paths`). Un service qui le charge par `models:/duree-course-taxi@champion` n'a besoin de rien d'autre.
"""
from __future__ import annotations

import json

import mlflow.pyfunc
import numpy as np
import pandas as pd


class TaxiEtaModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=context.artifacts["booster"])
        self.zones = pd.read_csv(context.artifacts["zones"], index_col="LocationID")
        with open(context.artifacts["meta"]) as f:
            self.meta = json.load(f)

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        from taxi_eta import features

        df = pd.DataFrame(model_input).copy()
        missing = [c for c in ("pickup_datetime", "PULocationID", "DOLocationID") if c not in df.columns]
        if missing:
            raise ValueError(f"colonnes manquantes : {missing}")
        if "passenger_count" not in df.columns:
            df["passenger_count"] = np.nan
        X = features.build(df, self.zones)
        raw = self.booster.predict(X[self.meta["features"]])
        minutes = np.exp(raw) if self.meta["log_target"] else raw
        minutes = np.clip(minutes, self.meta["min_minutes"], self.meta["max_minutes"])
        return pd.DataFrame({"duree_min": minutes.round(2)})
