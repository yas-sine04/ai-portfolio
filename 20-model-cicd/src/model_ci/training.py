"""Entraînement d'un modèle sur une fenêtre de mois, enregistrement dans le registre MLflow.

Des « fautes » peuvent être injectées pour vérifier que le pipeline les arrête (scripts/scenarios.py).
Elles imitent des erreurs réelles : fuseau horaire mal converti, variables perdues dans une refonte,
coquille dans la configuration.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import mlflow
import pandas as pd
import taxi_eta
from mlflow.models import ModelSignature
from mlflow.tracking import MlflowClient
from mlflow.types.schema import ColSpec, Schema
from taxi_eta import config as tconfig
from taxi_eta import data, features, models

from . import config

FAULTS = {
    "aucune": "entraînement normal",
    "fuseau-horaire": "heures de prise en charge converties à tort de UTC vers New York (−5 h) à l'entraînement",
    "sans-geometrie": "variables de géométrie des zones perdues dans une refonte",
    "peu-arbres": "coquille de configuration : 60 arbres au lieu de 1 095",
    "zones-decalees": "identifiants de zones décalés d'un cran (jointure faite sur un index à partir de 0)",
}
SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("datetime", "pickup_datetime"), ColSpec("long", "PULocationID"),
                   ColSpec("long", "DOLocationID"), ColSpec("double", "passenger_count", required=False)]),
    outputs=Schema([ColSpec("double", "duree_min")]))


def setup_tracking() -> None:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT)
    if exp is None:
        config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(config.EXPERIMENT, artifact_location=config.ARTIFACTS.as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)


def load_window(months: list[str], sample: int | None, seed: int) -> pd.DataFrame:
    df, _ = data.load_months(months)
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
    return df


def train(months: list[str], alias: str, seed: int = 0, fault: str = "aucune", sample: int | None = None,
          tags: dict | None = None) -> dict:
    if fault not in FAULTS:
        raise ValueError(f"faute inconnue : {fault}")
    setup_tracking()
    sample = config.TRAIN_SAMPLE if sample is None else sample
    df = load_window(months, sample, seed)
    if fault == "fuseau-horaire":
        df = df.assign(pickup_datetime=df["pickup_datetime"] - pd.Timedelta(hours=5))
    elif fault == "zones-decalees":   # chaque identifiant devient le suivant (263 revient à 1) : tous restent valides
        df = df.assign(PULocationID=df["PULocationID"] % 263 + 1, DOLocationID=df["DOLocationID"] % 263 + 1)
    zones = data.zone_table()
    X = features.build(df, zones)
    y = df["duration_min"].to_numpy()
    groups = [g for g in features.GROUPS if not (fault == "sans-geometrie" and g == "geometrie")]
    cols = features.select(X, groups)
    n_rounds = 60 if fault == "peu-arbres" else config.NUM_BOOST_ROUND
    params = {**config.PARAMS, "seed": seed}

    with mlflow.start_run(run_name=f"entrainement-{alias}", tags={"alias_vise": alias, "faute": fault,
                                                                   **(tags or {})}) as run:
        mlflow.log_params({"mois": ",".join(months), "echantillon": len(df), "graine": seed, "faute": fault,
                           "objectif": config.OBJECTIVE, "num_boost_round": n_rounds, **config.PARAMS})
        t = time.time()
        booster, log_target = models.fit_lgb(X, y, cols, config.OBJECTIVE, params, num_boost_round=n_rounds)
        mlflow.log_metric("duree_entrainement_s", time.time() - t)
        version = register_booster(booster, log_target, cols, df)
        client = MlflowClient()
        client.set_registered_model_alias(config.MODEL_NAME, alias, version)
        client.set_model_version_tag(config.MODEL_NAME, str(version), "faute", fault)
        client.set_model_version_tag(config.MODEL_NAME, str(version), "mois", ",".join(months))
        return {"version": version, "alias": alias, "run_id": run.info.run_id, "mois": months, "faute": fault,
                "graine": seed, "lignes": len(df), "duree_s": round(time.time() - t, 1)}


def register_booster(booster, log_target: bool, cols: list[str], df: pd.DataFrame) -> int:
    """Enregistre un booster LightGBM comme modèle pyfunc (modèle depuis le code) dans le registre, run actif."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        booster.save_model(tmp / "model.txt")
        data.zone_table().to_csv(tmp / "zones.csv")
        (tmp / "meta.json").write_text(json.dumps({"features": cols, "log_target": log_target,
                                                  "min_minutes": tconfig.MIN_MINUTES,
                                                  "max_minutes": tconfig.MAX_MINUTES}))
        example = df[features.REQUEST_COLUMNS].head(3).reset_index(drop=True).astype(
            {"PULocationID": "int64", "DOLocationID": "int64", "passenger_count": "float64"})
        info = mlflow.pyfunc.log_model(
            name="modele", python_model=str(Path(__file__).with_name("pyfunc_entry.py")),
            code_paths=[str(Path(taxi_eta.__file__).parent)],
            artifacts={k: str(tmp / f) for k, f in [("booster", "model.txt"), ("zones", "zones.csv"),
                                                     ("meta", "meta.json")]},
            signature=SIGNATURE, input_example=example,
            pip_requirements=["mlflow-skinny", "lightgbm", "pandas", "numpy", "pyarrow"],
            registered_model_name=config.MODEL_NAME)
    return int(info.registered_model_version)


def load(alias: str):
    mlflow.set_tracking_uri(config.TRACKING_URI)
    return mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{alias}")


def alias_version(alias: str) -> int | None:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    try:
        return int(MlflowClient().get_model_version_by_alias(config.MODEL_NAME, alias).version)
    except mlflow.exceptions.MlflowException:
        return None
