"""Petites aides autour de MLflow : expérience, contexte de reproductibilité, jeux de données."""
from __future__ import annotations

import subprocess
import warnings

import mlflow
import mlflow.data
import pandas as pd

from . import config

TLC_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{}.parquet"


def setup(experiment: str = config.EXPERIMENT, tracking_uri: str | None = None) -> str:
    mlflow.set_tracking_uri(tracking_uri or config.TRACKING_URI)
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(experiment, artifact_location=config.ARTIFACTS.as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)   # sinon les runs partent dans « Default »
    return exp_id


def git_context() -> dict[str, str]:
    """Commit et état du dépôt : un run doit pouvoir être relié au code exact qui l'a produit."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PROJECT, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=config.PROJECT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return {"git_commit": sha, "git_modifie": str(bool(dirty)).lower()}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "inconnu", "git_modifie": "inconnu"}


_DATASETS: dict[tuple, object] = {}


def log_dataset(df: pd.DataFrame, months: list[str], context: str) -> None:
    """Trace la provenance (URL TLC), le schéma et l'empreinte du jeu de données utilisé.

    L'empreinte se calcule une fois par jeu (environ 9 s sur un mois), puis se réutilise pour chaque run.
    """
    key = (id(df), len(df), tuple(months))
    if key not in _DATASETS:
        with warnings.catch_warnings():   # avertissement générique sur les colonnes entières, sans objet ici
            warnings.simplefilter("ignore", UserWarning)
            _DATASETS[key] = mlflow.data.from_pandas(
                df, source=", ".join(TLC_URL.format(m) for m in months), name=f"yellow_{'+'.join(months)}",
                targets="duration_min")
    mlflow.log_input(_DATASETS[key], context=context)
