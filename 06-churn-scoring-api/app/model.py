"""Chargement du modèle et prédiction. Réutilise le préprocessing du projet 01 et l'explicabilité du 04."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn.data import add_features
from churn_explain.explainer import ChurnExplainer

from .schemas import Customer

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"


def risk_level(p: float, threshold: float) -> str:
    if p >= max(threshold, 0.6):
        return "élevé"
    if p >= threshold * 0.6:
        return "moyen"
    return "faible"


class ChurnModel:
    def __init__(self, path: Path | str | None = None):
        path = Path(path or os.getenv("MODEL_PATH", DEFAULT_MODEL))
        if not path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {path}. Lancez scripts/package_model.sh")
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.features: list[str] = bundle["features"]
        self.model_name = bundle.get("model_name", "unknown")
        self.version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        self.trained_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        meta = path.with_name("metrics.json")
        self.metrics = json.loads(meta.read_text()).get("test_metrics", {}) if meta.exists() else {}
        background = path.with_name("explain_background.parquet")
        self.explainer = None
        if "explain_pipeline" in bundle and background.exists():
            self.explainer = ChurnExplainer(bundle["explain_pipeline"], pd.read_parquet(background))

    def to_frame(self, customers: list[Customer]) -> pd.DataFrame:
        rows = []
        for c in customers:
            d = c.model_dump(exclude={"customer_id"})
            d["senior_citizen"] = "Yes" if d["senior_citizen"] else "No"
            if d["total_charges"] is None:
                d["total_charges"] = d["tenure"] * d["monthly_charges"]
            rows.append(d)
        return add_features(pd.DataFrame(rows))[self.features]

    def predict(self, customers: list[Customer], explain: bool = False) -> list[dict]:
        X = self.to_frame(customers)
        proba = self.pipeline.predict_proba(X)[:, 1]
        out = []
        for i, (c, p) in enumerate(zip(customers, proba)):
            p = float(np.clip(p, 0, 1))
            item = {"customer_id": c.customer_id, "churn_probability": round(p, 4),
                    "risk_level": risk_level(p, self.threshold), "contact_recommended": p >= self.threshold,
                    "threshold": self.threshold, "model_version": self.version, "reasons": None}
            if explain and self.explainer is not None:
                item["reasons"] = self.explainer.reasons(X.iloc[[i]], top_k=3)
            out.append(item)
        return out
