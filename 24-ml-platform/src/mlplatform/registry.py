"""Registre MLflow : versions, alias (« champion », « candidat », « precedent ») et chargement des modèles."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from taxi_eta import features

from . import config


def client() -> MlflowClient:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    return MlflowClient()


def setup_experiment() -> str:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT)
    if exp is not None:
        exp_id = exp.experiment_id
    elif config.TRACKING_URI.startswith("sqlite"):          # registre local : artefacts sur disque
        config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(config.EXPERIMENT, artifact_location=config.ARTIFACTS.as_uri())
    else:                                                   # serveur : il range les artefacts lui-même (S3)
        exp_id = mlflow.create_experiment(config.EXPERIMENT)
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def alias_version(alias: str) -> int | None:
    try:
        return int(client().get_model_version_by_alias(config.MODEL_NAME, alias).version)
    except MlflowException:
        return None


def set_alias(alias: str, version: int) -> None:
    client().set_registered_model_alias(config.MODEL_NAME, alias, str(version))


def tag(version: int, key: str, value: str) -> None:
    client().set_model_version_tag(config.MODEL_NAME, str(version), key, value)


def version_info(version: int) -> dict:
    v = client().get_model_version(config.MODEL_NAME, str(version))
    return {"version": int(v.version), "run_id": v.run_id, "tags": dict(v.tags), "aliases": list(v.aliases)}


def load_pyfunc(version: int):
    mlflow.set_tracking_uri(config.TRACKING_URI)
    return mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/{version}")


@dataclass
class Booster:
    """Le modèle tel que le service l'utilise : booster LightGBM, zones et référence de dérive de sa fenêtre."""
    version: int
    booster: lgb.Booster
    meta: dict
    zones: pd.DataFrame
    reference: dict | None

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        X = features.build(df, self.zones)
        raw = self.booster.predict(X[self.meta["features"]], num_threads=1)
        minutes = np.exp(raw) if self.meta["log_target"] else raw
        return np.clip(minutes, self.meta["min_minutes"], self.meta["max_minutes"]), X


def load_booster(version: int, dest: Path | None = None) -> Booster:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    dest = dest or config.WORK / "modeles" / f"v{version}"
    if not (dest / "artifacts" / "model.txt").exists():
        mlflow.artifacts.download_artifacts(f"models:/{config.MODEL_NAME}/{version}", dst_path=str(dest))
    art = dest / "artifacts"
    run_id = client().get_model_version(config.MODEL_NAME, str(version)).run_id
    try:
        ref_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="reference.json",
                                                       dst_path=str(dest))
        reference = json.loads(Path(ref_path).read_text())
    except (MlflowException, OSError):
        reference = None                                  # pas de PSI publié pour cette version
    return Booster(version, lgb.Booster(model_file=str(art / "model.txt")),
                   json.loads((art / "meta.json").read_text()),
                   pd.read_csv(art / "zones.csv", index_col="LocationID"), reference)
