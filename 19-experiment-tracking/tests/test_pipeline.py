"""De bout en bout sur la ville miniature : dev, test, registre, chargement par alias."""
import json

import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from taxi_eta import config, train


def test_dev_then_test_then_registry(project):
    train.run_dev()
    sel = json.loads(train.SELECTION.read_text())
    dev = json.loads(train.METRICS_DEV.read_text())
    assert sel["choix"] in {"lgbm-optuna", "lgbm-defaut"}
    assert not any("FUITE" in k for k in sel["candidats_mae_val"])
    # le modèle appris bat la médiane globale sur cette ville où la durée dépend de la distance
    assert dev["validation"][sel["choix"]]["mae"] < dev["validation"]["reference-mediane-globale"]["mae"]

    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT])
    names = set(runs["tags.mlflow.runName"])
    assert {"reference-mediane-paire", "ridge-log", "lgbm-defaut", "optuna-lgbm", "lgbm-optuna",
            "lgbm-defaut-FUITE-distance-mesuree", "essai-00", "essai-01"} <= names
    trial = runs[runs["tags.mlflow.runName"] == "essai-00"].iloc[0]
    parent = runs[runs["tags.mlflow.runName"] == "optuna-lgbm"].iloc[0]
    assert trial["tags.mlflow.parentRunId"] == parent["run_id"]
    assert runs["tags.git_commit"].notna().all()

    train.run_test()
    out = json.loads(train.METRICS_TEST.read_text())
    assert out["version_registre"] == 1
    assert {"champion", "references", "champion_vs_reference", "mae_par_heure"} <= out.keys()

    # le test ne se relit pas
    with pytest.raises(SystemExit, match="déjà"):
        train.run_test()

    # le modèle enregistré est autonome : commande brute en entrée, minutes en sortie
    mv = MlflowClient().get_model_version_by_alias(config.MODEL_NAME, "champion")
    assert int(mv.version) == 1
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@champion")
    req = pd.DataFrame({"pickup_datetime": pd.to_datetime(["2024-03-05 08:15", "2024-03-05 03:00"]),
                        "PULocationID": [1, 2], "DOLocationID": [6, 2], "passenger_count": [1.0, 2.0]})
    pred = model.predict(req)
    assert list(pred.columns) == ["duree_min"]
    assert pred["duree_min"].iloc[0] > pred["duree_min"].iloc[1]   # 2 zones de distance > même zone
    assert pred["duree_min"].between(config.MIN_MINUTES, config.MAX_MINUTES).all()
