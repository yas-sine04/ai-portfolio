"""Le modèle surveillé (version du registre MLflow) et les réentraînements des politiques simulées."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from model_ci import config as ci_config
from model_ci import training
from taxi_eta import config as tconfig
from taxi_eta import data, features, models

from . import config


def _use_local_registry() -> None:
    """Le pipeline du projet 20, dirigé vers le registre de ce projet."""
    config.WORK.mkdir(parents=True, exist_ok=True)
    ci_config.TRACKING_URI = config.TRACKING_URI
    ci_config.ARTIFACTS = config.WORK / "mlartifacts"
    ci_config.EXPERIMENT = config.EXPERIMENT
    ci_config.MODEL_NAME = config.MODEL_NAME


@dataclass
class Predictor:
    booster: lgb.Booster
    columns: list[str]
    log_target: bool
    label: str = ""

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = features.build(df, data.zone_table())
        raw = self.booster.predict(X[self.columns], num_threads=4)
        minutes = np.exp(raw) if self.log_target else raw
        return np.clip(minutes, tconfig.MIN_MINUTES, tconfig.MAX_MINUTES)


def bootstrap() -> dict:
    """Entraîne et enregistre le champion de départ, si le registre n'en a pas."""
    _use_local_registry()
    if training.alias_version("champion") is not None:
        return {"version": training.alias_version("champion"), "deja_present": True}
    return training.train(config.CHAMPION_MONTHS, alias="champion", seed=0, sample=config.TRAIN_SAMPLE)


def load_champion() -> Predictor:
    """Charge le booster de la version « champion » depuis les artefacts du registre."""
    _use_local_registry()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    version = training.alias_version("champion")
    if version is None:
        raise SystemExit("aucun champion : lancer d'abord `python -m drift_monitor bootstrap`")
    dest = config.WORK / f"champion-v{version}"
    if not dest.exists():
        mlflow.artifacts.download_artifacts(f"models:/{config.MODEL_NAME}@champion", dst_path=str(dest))
    art = Path(dest) / "artifacts"
    meta = json.loads((art / "meta.json").read_text())
    return Predictor(lgb.Booster(model_file=str(art / "model.txt")), meta["features"], meta["log_target"],
                     label=f"{config.MODEL_NAME} v{version}")


def fit(df: pd.DataFrame, seed: int = 0, label: str = "") -> Predictor:
    """Réentraînement avec la recette exacte du champion (mêmes variables, perte et hyperparamètres)."""
    if config.TRAIN_SAMPLE and len(df) > config.TRAIN_SAMPLE:      # 0 : pas d'échantillonnage
        df = df.sample(n=config.TRAIN_SAMPLE, random_state=seed)
    X = features.build(df, data.zone_table())
    cols = features.select(X, list(features.GROUPS))
    booster, log_target = models.fit_lgb(X, df["duration_min"].to_numpy(), cols, ci_config.OBJECTIVE,
                                         {**ci_config.PARAMS, "seed": seed},
                                         num_boost_round=ci_config.NUM_BOOST_ROUND)
    return Predictor(booster, cols, log_target, label=label)
