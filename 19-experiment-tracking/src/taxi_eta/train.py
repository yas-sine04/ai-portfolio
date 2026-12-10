"""Toutes les expériences, tracées dans MLflow, en deux étapes séparées.

    python -m taxi_eta.train dev    # références, ridge, LightGBM, ablations, recherche Optuna ; choix sur février
    python -m taxi_eta.train test   # réentraîne le choix sur janvier + février, lit mars une seule fois, enregistre

L'étape `test` refuse de tourner deux fois (sauf --force) : le jeu de test ne sert pas à choisir.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import optuna
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, Schema
from mlflow.tracking import MlflowClient

from . import baselines, config, data, evaluate, features, models, tracking
from .serving import TaxiEtaModel

SELECTION = config.REPORTS / "selection.json"
METRICS_DEV = config.REPORTS / "metrics_dev.json"
METRICS_TEST = config.REPORTS / "metrics_test.json"
ALL_GROUPS = list(features.GROUPS)
N_TRIALS = int(os.environ.get("N_TRIALS", 40))
TUNE_TRAIN_ROWS, TUNE_VAL_ROWS = 1_000_000, 500_000


def _days(df: pd.DataFrame) -> np.ndarray:
    return df["pickup_datetime"].dt.strftime("%Y-%m-%d").to_numpy()


def _load(months: list[str]):
    df, counts = data.load_months(months)
    X = features.build(df, data.zone_table(), leaky=True)
    return df, X, df["duration_min"].to_numpy(), counts


def _log_eval(prefix: str, y: np.ndarray, pred: np.ndarray, days: np.ndarray) -> dict:
    m = evaluate.metrics(y, pred)
    m["mae_ic_bas"], m["mae_ic_haut"] = evaluate.bootstrap_mae(np.abs(pred - y), days)
    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in m.items()})
    return m


# ---------------------------------------------------------------------------------------------- dev

def run_dev() -> None:
    tracking.setup()
    t0 = time.time()
    tr, Xtr, ytr, c_tr = _load(config.TRAIN_MONTHS)
    va, Xva, yva, c_va = _load(config.VAL_MONTHS)
    days_va = _days(va)
    ctx = tracking.git_context()
    results: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}
    run_ids: dict[str, str] = {}
    print(f"données : {len(tr)} courses d'entraînement, {len(va)} de validation ({time.time() - t0:.0f} s)")

    def start(name: str, famille: str, **tags):
        run = mlflow.start_run(run_name=name, tags={"etape": "dev", "famille": famille, **ctx, **tags})
        tracking.log_dataset(tr, config.TRAIN_MONTHS, "training")
        tracking.log_dataset(va, config.VAL_MONTHS, "validation")
        return run

    # 1. Références sans apprentissage
    for model in [baselines.GlobalMedian(), baselines.PairMedian(), baselines.PairMedian(by_period=True)]:
        with start(f"reference-{model.name}", "reference"):
            if isinstance(model, baselines.PairMedian):
                mlflow.log_params({"par_tranche_horaire": model.by_period, "min_courses_par_case": model.min_count})
            t = time.time()
            p = model.fit(tr, ytr).predict(va)
            mlflow.log_metric("duree_entrainement_s", time.time() - t)
            results[f"reference-{model.name}"] = _log_eval("val", yva, p, days_va)
            preds[f"reference-{model.name}"] = p

    # 2. Régression ridge sur log(durée)
    with start("ridge-log", "lineaire"):
        mlflow.log_params({"alpha": 1.0, "cible": "log", "one_hot": "zones, heure, jour"})
        t = time.time()
        p = models.LogTarget(alpha=1.0).fit(Xtr, ytr).predict(Xva)
        mlflow.log_metric("duree_entrainement_s", time.time() - t)
        results["ridge-log"] = _log_eval("val", yva, p, days_va)

    # 3. LightGBM réglages par défaut, puis ablations par groupe de variables, puis la fuite de référence
    variants = [("lgbm-defaut", ALL_GROUPS, False)]
    variants += [(f"lgbm-defaut-sans-{g}", [h for h in ALL_GROUPS if h != g], False) for g in ALL_GROUPS]
    variants += [("lgbm-defaut-FUITE-distance-mesuree", ALL_GROUPS, True)]
    for name, groups, leaky in variants:
        famille = "fuite" if leaky else ("ablation" if "sans" in name else "lightgbm")
        with start(name, famille, fuite=str(leaky).lower()) as run:
            run_ids[name] = run.info.run_id
            cols = features.select(Xtr, groups, leaky=leaky)
            params, _ = models.lgb_params("l2")
            mlflow.log_params({"groupes": ",".join(groups), "n_variables": len(cols), "objectif": "l2",
                               "num_boost_round": 100, **{k: params[k] for k in ("learning_rate", "num_leaves")}})
            t = time.time()
            booster, lt = models.fit_lgb(Xtr, ytr, cols, "l2", num_boost_round=100)
            mlflow.log_metric("duree_entrainement_s", time.time() - t)
            p = models.predict_lgb(booster, lt, Xva)
            results[name] = _log_eval("val", yva, p, days_va)
            if name == "lgbm-defaut":
                preds[name] = p
        print(f"{name:40s} MAE val {results[name]['mae']:.3f}")

    # 4. Recherche d'hyperparamètres : un run parent, un run enfant par essai
    rng = np.random.default_rng(config.SEED)
    i_tr = rng.choice(len(tr), TUNE_TRAIN_ROWS, replace=False)
    i_va = rng.choice(len(va), TUNE_VAL_ROWS, replace=False)
    cols = features.select(Xtr, ALL_GROUPS)

    def objective(trial: optuna.Trial) -> float:
        obj = trial.suggest_categorical("objectif", list(models.OBJECTIVES))
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 1023, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 2000, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 100.0, log=True),
        }
        if obj == "huber":
            params["alpha"] = trial.suggest_float("huber_alpha", 1.0, 15.0)
        with mlflow.start_run(run_name=f"essai-{trial.number:02d}", nested=True,
                              tags={"etape": "dev", "famille": "optuna-essai", **ctx}):
            mlflow.log_params({"objectif": obj, **params})
            t = time.time()
            booster, lt = models.fit_lgb(Xtr.iloc[i_tr], ytr[i_tr], cols, obj, params, num_boost_round=1500,
                                         X_val=Xva.iloc[i_va], y_val=yva[i_va])
            mae = float(np.mean(np.abs(models.predict_lgb(booster, lt, Xva.iloc[i_va]) - yva[i_va])))
            mlflow.log_metrics({"val_echantillon_mae": mae, "best_iteration": booster.best_iteration,
                                "duree_entrainement_s": time.time() - t})
            trial.set_user_attr("best_iteration", booster.best_iteration)
        print(f"essai {trial.number:02d} {obj:7s} MAE {mae:.3f} ({booster.best_iteration} arbres)")
        return mae

    with start("optuna-lgbm", "optuna"):
        mlflow.log_params({"n_essais": N_TRIALS, "echantillon_entrainement": TUNE_TRAIN_ROWS,
                           "echantillon_validation": TUNE_VAL_ROWS, "sampler": "TPE", "graine": config.SEED})
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.SEED))
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=N_TRIALS)
        best = study.best_trial
        mlflow.log_metric("meilleur_val_echantillon_mae", best.value)
        mlflow.log_dict({"meilleur_essai": best.number, "params": best.params}, "meilleur_essai.json")
        history = [{"essai": t.number, "mae": t.value, **t.params} for t in study.trials]
        mlflow.log_dict(history, "historique_optuna.json")

    # 5. Meilleur essai réentraîné sur tout janvier, arrêt anticipé sur tout février
    best_params = dict(best.params)
    obj = best_params.pop("objectif")
    if "huber_alpha" in best_params:
        best_params["alpha"] = best_params.pop("huber_alpha")
    best_params["bagging_freq"] = 1
    with start("lgbm-optuna", "lightgbm") as run:
        mlflow.log_params({"objectif": obj, **best_params, "essai_optuna": best.number})
        t = time.time()
        booster, lt = models.fit_lgb(Xtr, ytr, cols, obj, best_params, num_boost_round=5000, X_val=Xva, y_val=yva)
        mlflow.log_metrics({"duree_entrainement_s": time.time() - t, "best_iteration": booster.best_iteration})
        p = models.predict_lgb(booster, lt, Xva)
        results["lgbm-optuna"] = _log_eval("val", yva, p, days_va)
        preds["lgbm-optuna"] = p
        imp = pd.Series(booster.feature_importance("gain"), index=booster.feature_name()).sort_values(ascending=False)
        mlflow.log_dict((imp / imp.sum()).round(4).to_dict(), "importance_gain.json")
        best_iteration = booster.best_iteration
        optuna_run_id = run.info.run_id

    # 6. Choix sur la validation, règle fixée d'avance : plus petite MAE hors fuite
    candidates = {k: v["mae"] for k, v in results.items() if "FUITE" not in k and "-sans-" not in k}
    chosen = min(candidates, key=candidates.get)
    paired = {
        f"{chosen}_vs_{ref}": evaluate.paired_bootstrap(np.abs(preds[chosen] - yva), np.abs(preds[ref] - yva), days_va)
        for ref in ("reference-mediane-paire-tranche", "lgbm-defaut") if ref != chosen
    }
    configs = {"lgbm-optuna": (obj, best_params, best_iteration, optuna_run_id),
               "lgbm-defaut": ("l2", {}, 100, run_ids["lgbm-defaut"])}
    if chosen not in configs:   # une référence ou la ridge battrait LightGBM : à traiter à la main
        raise SystemExit(f"choix inattendu : {chosen}")
    c_obj, c_params, c_iter, c_run = configs[chosen]
    selection = {"choix": chosen, "regle": "plus petite MAE de validation hors fuite et hors ablation",
                 "objectif": c_obj, "params": c_params, "best_iteration": c_iter,
                 "run_id_validation": c_run, "candidats_mae_val": candidates}
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(selection, indent=2, ensure_ascii=False))
    METRICS_DEV.write_text(json.dumps({
        "nettoyage": {**c_tr, **c_va}, "validation": results, "comparaisons_appariees_val": paired,
        "optuna": {"n_essais": N_TRIALS, "meilleur_essai": best.number, "meilleur_val_echantillon_mae": best.value},
    }, indent=2, ensure_ascii=False))
    print(f"choix : {chosen} (MAE val {candidates[chosen]:.3f}) ; durée totale {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------- test

def _register(booster, log_target: bool, cols: list[str], X_example: pd.DataFrame, run_id: str) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        booster.save_model(tmp / "model.txt")
        data.zone_table().to_csv(tmp / "zones.csv")
        (tmp / "meta.json").write_text(json.dumps({
            "features": cols, "log_target": log_target,
            "min_minutes": config.MIN_MINUTES, "max_minutes": config.MAX_MINUTES}))
        example = X_example[features.REQUEST_COLUMNS].head(5).reset_index(drop=True).astype(
            {"PULocationID": "int64", "DOLocationID": "int64", "passenger_count": "float64"})
        model = TaxiEtaModel()
        # Signature explicite : identifiants en entiers 64 bits, nombre de passagers facultatif.
        signature = ModelSignature(
            inputs=Schema([ColSpec("datetime", "pickup_datetime"), ColSpec("long", "PULocationID"),
                           ColSpec("long", "DOLocationID"), ColSpec("double", "passenger_count", required=False)]),
            outputs=Schema([ColSpec("double", "duree_min")]))
        info = mlflow.pyfunc.log_model(
            name="modele", python_model=model, code_paths=[str(Path(__file__).parent)],
            artifacts={"booster": str(tmp / "model.txt"), "zones": str(tmp / "zones.csv"),
                       "meta": str(tmp / "meta.json")},
            signature=signature, input_example=example,
            pip_requirements=["mlflow", "lightgbm", "pandas", "numpy", "pyarrow"],
            registered_model_name=config.MODEL_NAME,
        )
    client = MlflowClient()
    version = int(info.registered_model_version)
    client.set_registered_model_alias(config.MODEL_NAME, "champion", version)
    client.set_model_version_tag(config.MODEL_NAME, str(version), "run_id_validation", str(run_id))
    return version


def run_test(force: bool = False) -> None:
    if METRICS_TEST.exists() and not force:
        raise SystemExit(f"{METRICS_TEST} existe déjà : le test a été lu. Utiliser --force en connaissance de cause.")
    sel = json.loads(SELECTION.read_text())
    tracking.setup()
    ctx = tracking.git_context()
    fit_months = config.TRAIN_MONTHS + config.VAL_MONTHS
    tr, Xtr, ytr, _ = _load(fit_months)
    te, Xte, yte, c_te = _load(config.TEST_MONTHS)
    days = _days(te)
    cols = features.select(Xtr, ALL_GROUPS)
    out = {"choix": sel["choix"], "entrainement": fit_months, "test": config.TEST_MONTHS, "nettoyage_test": c_te}

    with mlflow.start_run(run_name="champion", tags={"etape": "test", "famille": "lightgbm", **ctx}) as run:
        tracking.log_dataset(tr, fit_months, "training")
        tracking.log_dataset(te, config.TEST_MONTHS, "test")
        n_iter = sel["best_iteration"]
        mlflow.log_params({"objectif": sel["objectif"], **sel["params"], "num_boost_round": n_iter,
                           "mois_entrainement": ",".join(fit_months)})
        t = time.time()
        booster, lt = models.fit_lgb(Xtr, ytr, cols, sel["objectif"], sel["params"], num_boost_round=n_iter)
        mlflow.log_metric("duree_entrainement_s", time.time() - t)
        p_champ = models.predict_lgb(booster, lt, Xte)
        out["champion"] = _log_eval("test", yte, p_champ, days)

        # Références réentraînées sur les mêmes mois, comparées sur les mêmes courses
        refs = {"reference-mediane-paire-tranche": baselines.PairMedian(by_period=True),
                "reference-mediane-globale": baselines.GlobalMedian()}
        out["references"] = {}
        for name, model in refs.items():
            p = model.fit(tr, ytr).predict(te)
            out["references"][name] = evaluate.metrics(yte, p)
            out["references"][name]["mae_ic_bas"], out["references"][name]["mae_ic_haut"] = \
                evaluate.bootstrap_mae(np.abs(p - yte), days)
            if name == "reference-mediane-paire-tranche":
                out["champion_vs_reference"] = evaluate.paired_bootstrap(np.abs(p_champ - yte), np.abs(p - yte), days)
                mlflow.log_metric("test_gain_mae_vs_reference", -out["champion_vs_reference"]["delta_mae"])
                np.save(config.REPORTS / "pred_reference_test.npy", p.astype("float32"))
        np.save(config.REPORTS / "pred_champion_test.npy", p_champ.astype("float32"))

        # Erreur par heure, pour la figure
        hours = te["pickup_datetime"].dt.hour.to_numpy()
        p_ref = np.load(config.REPORTS / "pred_reference_test.npy")
        out["mae_par_heure"] = {
            int(h): {"champion": float(np.mean(np.abs(p_champ - yte)[hours == h])),
                     "reference": float(np.mean(np.abs(p_ref - yte)[hours == h])),
                     "courses": int((hours == h).sum())} for h in range(24)}
        out["version_registre"] = _register(booster, lt, cols, te, sel["run_id_validation"])
        out["run_id"] = run.info.run_id

    # Transparence : le modèle de validation (janvier seul) sur le même test, sans rien en déduire
    with mlflow.start_run(run_name="lgbm-optuna-janvier-seul", tags={"etape": "test", "famille": "lightgbm", **ctx}):
        tr1, Xtr1, ytr1, _ = _load(config.TRAIN_MONTHS)
        b1, lt1 = models.fit_lgb(Xtr1, ytr1, cols, sel["objectif"], sel["params"], num_boost_round=n_iter)
        out["janvier_seul"] = _log_eval("test", yte, models.predict_lgb(b1, lt1, Xte), days)

    METRICS_TEST.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("champion", "champion_vs_reference", "version_registre")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etape", choices=["dev", "test"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_dev() if args.etape == "dev" else run_test(args.force)


if __name__ == "__main__":
    main()
