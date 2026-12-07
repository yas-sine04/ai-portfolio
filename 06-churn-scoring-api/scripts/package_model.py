"""Copie le modèle entraîné (projet 01) et un échantillon de fond pour SHAP dans models/.

Usage : python scripts/package_model.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

from churn.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from churn.data import load_dataset, split_xy

DEST = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    DEST.mkdir(exist_ok=True)
    shutil.copy2(MODELS_DIR / "churn_model.joblib", DEST / "churn_model.joblib")
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text())
    (DEST / "metrics.json").write_text(json.dumps(
        {"model": metrics["model"], "test_metrics": metrics["test_metrics"]}, indent=2, ensure_ascii=False))
    X, y = split_xy(load_dataset())
    X_train, X_test, _, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    X_train.sample(200, random_state=0).to_parquet(DEST / "explain_background.parquet", index=False)
    # Échantillon de référence pour les tests de non-régression (prédictions offline attendues)
    X_test.head(50).assign(churn=y_test.head(50).values).to_parquet(DEST / "reference_sample.parquet", index=False)
    print(f"Modèle empaqueté dans {DEST}")


if __name__ == "__main__":
    main()
