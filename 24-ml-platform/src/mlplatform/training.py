"""Entraînement d'une version sur une fenêtre de dates du lac, avec la recette du projet 20, et enregistrement."""
from __future__ import annotations

import time

import mlflow
import pandas as pd
from model_ci import config as ci_config
from model_ci.training import register_booster
from taxi_eta import data, features, models

from . import config, drift, ingest, registry
from .storage import Store


def months_between(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    return list(pd.period_range(start, end - pd.Timedelta(seconds=1), freq="M").strftime("%Y-%m"))


def window(lake: Store, start, end) -> pd.DataFrame:
    """Toutes les courses du lac prises en charge dans [start, end) : rien au-delà de `end`."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    ingest.stage(months_between(start, end), lake)
    df, _ = data.load_months(months_between(start, end), raw=config.CACHE)
    df = df[(df["pickup_datetime"] >= start) & (df["pickup_datetime"] < end)]
    return df.reset_index(drop=True)


def train(lake: Store, start, end, trigger: str, seed: int = 0, log=print) -> dict:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    registry.setup_experiment()
    df = window(lake, start, end)
    if config.TRAIN_SAMPLE and len(df) > config.TRAIN_SAMPLE:
        df = df.sample(n=config.TRAIN_SAMPLE, random_state=seed).reset_index(drop=True)
    zones = data.zone_table(str(config.CACHE))
    X = features.build(df, zones)
    cols = features.select(X, list(features.GROUPS))
    label = f"{start:%Y-%m-%d} → {end:%Y-%m-%d}"
    log(f"entraînement sur {label} ({len(df):,} courses)".replace(",", " "))
    with mlflow.start_run(run_name=f"entrainement {label}", tags={"declencheur": trigger}) as run:
        mlflow.log_params({"fenetre_debut": f"{start:%Y-%m-%d}", "fenetre_fin": f"{end:%Y-%m-%d}",
                           "lignes": len(df), "graine": seed, "objectif": ci_config.OBJECTIVE,
                           "num_boost_round": ci_config.NUM_BOOST_ROUND, **ci_config.PARAMS})
        t = time.time()
        booster, log_target = models.fit_lgb(X, df["duration_min"].to_numpy(), cols, ci_config.OBJECTIVE,
                                             {**ci_config.PARAMS, "seed": seed},
                                             num_boost_round=ci_config.NUM_BOOST_ROUND)
        duration = time.time() - t
        mlflow.log_metric("duree_entrainement_s", duration)
        version = register_booster(booster, log_target, cols, df)
        ref = X.sample(n=min(len(X), 50_000), random_state=0)
        mlflow.log_dict(drift.reference(ref, f"{config.MODEL_NAME} v{version}"), "reference.json")
    for k, v in {"fenetre": label, "declencheur": trigger, "mois": ",".join(months_between(start, end))}.items():
        registry.tag(version, k, v)
    return {"version": version, "run_id": run.info.run_id, "fenetre": [f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"],
            "lignes": len(df), "duree_entrainement_s": round(duration, 1), "frame": df}
