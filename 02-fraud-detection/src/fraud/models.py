"""Stratégies de modélisation comparées pour le déséquilibre de classes."""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE

LGBM_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                   random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)


def strategies(pos_weight: float) -> dict:
    """Nom -> estimateur scikit-learn compatible (fit / predict_proba)."""
    return {
        "logreg": Pipeline([("scale", StandardScaler()),
                            ("model", LogisticRegression(max_iter=3000))]),
        "logreg_balanced": Pipeline([("scale", StandardScaler()),
                                     ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "lgbm": LGBMClassifier(**LGBM_PARAMS),
        # sqrt du ratio : compromis classique, le ratio complet sur-pondère et dégrade la précision
        "lgbm_weighted": LGBMClassifier(**LGBM_PARAMS, scale_pos_weight=pos_weight ** 0.5),
        "lgbm_smote": ImbPipeline([("scale", StandardScaler()),
                                   ("smote", SMOTE(sampling_strategy=0.05, k_neighbors=3, random_state=RANDOM_STATE)),
                                   ("model", LGBMClassifier(**LGBM_PARAMS))]),
        "lgbm_undersample": ImbPipeline([("under", RandomUnderSampler(sampling_strategy=0.05,
                                                                      random_state=RANDOM_STATE)),
                                         ("model", LGBMClassifier(**LGBM_PARAMS))]),
        "xgboost_weighted": XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=5,
                                          subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
                                          scale_pos_weight=pos_weight ** 0.5, eval_metric="aucpr",
                                          random_state=RANDOM_STATE, n_jobs=-1),
    }


class IsolationForestScorer:
    """Baseline non supervisée : n'utilise pas les labels, score d'anomalie ramené dans [0, 1]."""

    def __init__(self, contamination: float = 0.002):
        self.model = IsolationForest(n_estimators=300, contamination=contamination,
                                     random_state=RANDOM_STATE, n_jobs=-1)

    def fit(self, X, y=None):
        self.model.fit(X)
        s = -self.model.score_samples(X)
        self.lo_, self.hi_ = s.min(), s.max()
        return self

    def predict_proba(self, X):
        import numpy as np
        s = (-self.model.score_samples(X) - self.lo_) / (self.hi_ - self.lo_)
        s = np.clip(s, 0, 1)
        return np.column_stack([1 - s, s])
