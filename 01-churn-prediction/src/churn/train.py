"""Entraînement : comparaison de modèles en CV, tuning, seuil métier, évaluation test.
Les modèles sont mono-thread : le parallélisme est fait au niveau de la CV (évite la sur-souscription CPU).

Usage : python -m churn.train
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import evaluate
from .business import best_threshold, campaign_profit
from .config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from .data import load_dataset, split_xy
from .features import build_preprocessor


@dataclass
class Candidate:
    name: str
    estimator: object
    scale: bool
    search_space: dict | None = None


def candidates(pos_weight: float) -> list[Candidate]:
    return [
        Candidate(
            "logistic_regression",
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            scale=True,
            search_space={"model__C": loguniform(1e-3, 10)},
        ),
        Candidate(
            "random_forest",
            RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   n_jobs=1, random_state=RANDOM_STATE),
            scale=False,
            search_space={"model__max_depth": randint(4, 16), "model__min_samples_leaf": randint(1, 30),
                          "model__max_features": uniform(0.2, 0.6)},
        ),
        Candidate(
            "xgboost",
            XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                          n_jobs=1, random_state=RANDOM_STATE),
            scale=False,
            search_space={"model__max_depth": randint(2, 7), "model__learning_rate": loguniform(0.01, 0.2),
                          "model__n_estimators": randint(100, 700), "model__min_child_weight": randint(1, 20),
                          "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5),
                          "model__reg_lambda": loguniform(0.1, 20)},
        ),
        Candidate(
            "lightgbm",
            LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=pos_weight,
                           random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
            scale=False,
            search_space={"model__num_leaves": randint(4, 40), "model__learning_rate": loguniform(0.01, 0.2),
                          "model__n_estimators": randint(100, 700), "model__min_child_samples": randint(5, 100),
                          "model__colsample_bytree": uniform(0.5, 0.5), "model__reg_lambda": loguniform(0.1, 20)},
        ),
    ]


def make_pipeline(c: Candidate, X: pd.DataFrame) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(X, scale=c.scale)), ("model", clone(c.estimator))])


def main(n_iter: int = 20) -> dict:
    t0 = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train {X_train.shape}, test {X_test.shape}, taux de churn {y.mean():.1%}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # 1) Tuning + comparaison en validation croisée (sur le train uniquement)
    leaderboard, tuned = [], {}
    for c in candidates(pos_weight):
        search = RandomizedSearchCV(
            make_pipeline(c, X_train), c.search_space, n_iter=n_iter, scoring="average_precision",
            cv=cv, random_state=RANDOM_STATE, n_jobs=-1, refit=False)
        search.fit(X_train, y_train)
        best = make_pipeline(c, X_train).set_params(**search.best_params_)
        scores = cross_validate(best, X_train, y_train, cv=cv, n_jobs=-1,
                                scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision",
                                         "brier": "neg_brier_score"})
        row = {
            "model": c.name,
            "cv_roc_auc": scores["test_roc_auc"].mean(), "cv_roc_auc_std": scores["test_roc_auc"].std(),
            "cv_pr_auc": scores["test_pr_auc"].mean(), "cv_pr_auc_std": scores["test_pr_auc"].std(),
        }
        leaderboard.append(row)
        tuned[c.name] = (best, {k.replace("model__", ""): v for k, v in search.best_params_.items()})
        print(f"  {c.name:20s} ROC-AUC {row['cv_roc_auc']:.4f} ± {row['cv_roc_auc_std']:.4f} | "
              f"PR-AUC {row['cv_pr_auc']:.4f} ± {row['cv_pr_auc_std']:.4f}")

    lb = pd.DataFrame(leaderboard).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    best_name = lb.loc[0, "model"]
    best_pipe, best_params = tuned[best_name]
    print(f"Meilleur modèle (PR-AUC CV) : {best_name}")

    # La pondération des classes déforme les probabilités : on calibre (Platt, CV interne)
    # pour que l'API renvoie de vraies probabilités exploitables par le métier.
    # ensemble=False : un seul modèle + un calibrateur appris sur des prédictions out-of-fold,
    # au lieu de 5 copies du pipeline (latence d'inférence divisée par ~5 dans l'API).
    uncalibrated = clone(best_pipe)
    best_pipe = CalibratedClassifierCV(best_pipe, method="sigmoid", cv=5, ensemble=False)

    # 2) Seuil métier choisi sur des prédictions out-of-fold du TRAIN (pas de fuite vers le test)
    oof = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    threshold, _, grid, profits_oof = best_threshold(y_train.values, oof, X_train["monthly_charges"].values)
    print(f"Seuil optimal (profit, OOF train) : {threshold:.2f}")

    # 3) Fit final sur tout le train, évaluation unique sur le test
    best_pipe.fit(X_train, y_train)
    proba_test = best_pipe.predict_proba(X_test)[:, 1]
    proba_uncal = uncalibrated.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    brier_before = float(((proba_uncal - y_test.values) ** 2).mean())
    test_metrics = evaluate.classification_metrics(y_test.values, proba_test, threshold)
    mc = X_test["monthly_charges"].values
    profit = {
        "model_at_optimal_threshold": campaign_profit(y_test.values, proba_test >= threshold, mc),
        "model_at_0.5": campaign_profit(y_test.values, proba_test >= 0.5, mc),
        "contact_everyone": campaign_profit(y_test.values, np.ones_like(proba_test), mc),
        "contact_nobody": 0.0,
    }
    test_metrics["campaign_profit_usd"] = profit
    test_metrics["lift_top_decile"] = evaluate.lift_at(y_test.values, proba_test, 0.1)
    test_metrics["brier_before_calibration"] = brier_before

    # 4) Rapports
    evaluate.plot_all(y_test.values, proba_test, threshold, mc, FIGURES_DIR, best_name)
    evaluate.plot_model_comparison(lb, FIGURES_DIR)
    lb.to_csv(REPORTS_DIR / "leaderboard.csv", index=False)

    metadata = {
        "model": best_name,
        "best_params": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                        for k, v in best_params.items()},
        "threshold": threshold,
        "features": list(X_train.columns),
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
        "test_metrics": test_metrics,
        "leaderboard": lb.round(4).to_dict(orient="records"),
        "training_seconds": round(time.time() - t0, 1),
    }
    # `explain_pipeline` : même modèle non calibré, utilisé pour SHAP (la calibration sigmoïde est
    # monotone, donc l'ordre des risques et le sens des contributions sont préservés).
    joblib.dump({"pipeline": best_pipe, "explain_pipeline": uncalibrated, "threshold": threshold,
                 "features": list(X_train.columns), "model_name": best_name},
                MODELS_DIR / "churn_model.joblib")
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(json.dumps(test_metrics, indent=2))
    return metadata


if __name__ == "__main__":
    main()
