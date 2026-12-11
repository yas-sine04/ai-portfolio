"""Référence simple : TF-IDF (mots et bigrammes) + régression logistique, apprise sur les mêmes critiques.

C'est aussi le point le plus rapide du compromis exactitude-latence : un transformeur optimisé doit
justifier son coût face à elle.
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import config, data

C_GRID = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def _logistic(c: float) -> LogisticRegression:
    """scikit-learn ≥ 1.10 remplace C par alpha = 1/C (mêmes résultats) ; les versions antérieures n'ont que C."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1 / c, max_iter=2000)
    return LogisticRegression(C=c, max_iter=2000)


def make(c: float) -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000,
                                               sublinear_tf=True, strip_accents=None, lowercase=True)),
                     ("lr", _logistic(c))])


def fit(log=print) -> dict:
    tr, dv = data.train(), data.dev()
    scores = {}
    for c in C_GRID:
        m = make(c).fit(tr["texte"], tr["etiquette"])
        scores[c] = float((m.predict(dv["texte"]) == dv["etiquette"]).mean())
        log(f"TF-IDF C={c} : exactitude de validation {scores[c]:.4f}")
    best = max(scores, key=scores.get)
    t = time.time()
    model = make(best).fit(tr["texte"], tr["etiquette"])
    out = {"critiques": len(tr), "C": best, "validation": scores, "duree_entrainement_s": round(time.time() - t, 1)}
    config.WORK.mkdir(parents=True, exist_ok=True)
    with open(config.WORK / "tfidf.pkl", "wb") as f:     # modèle produit localement par ce script
        pickle.dump(model, f)
    (config.REPORTS / "baseline.json").write_text(json.dumps(out, indent=1))
    return out


def load() -> Pipeline:
    with open(config.WORK / "tfidf.pkl", "rb") as f:
        return pickle.load(f)


def predict_proba(model: Pipeline, texts: list[str]) -> np.ndarray:
    return model.predict_proba(texts)[:, 1]
