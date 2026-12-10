"""Chemins et constantes du projet."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("TAXI_RAW", PROJECT.parent / "data" / "raw" / "nyc_taxi"))
REPORTS = PROJECT / "reports"
FIGURES = REPORTS / "figures"

# Suivi MLflow : base SQLite locale et artefacts sur disque (même schéma qu'un serveur partagé).
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT / 'mlflow.db'}")
ARTIFACTS = PROJECT / "mlartifacts"
EXPERIMENT = "duree-course-taxi"
MODEL_NAME = "duree-course-taxi"

# Découpage temporel : on apprend sur le passé, on choisit sur le mois suivant, on teste sur le dernier.
TRAIN_MONTHS = ["2024-01"]
VAL_MONTHS = ["2024-02"]
TEST_MONTHS = ["2024-03"]

MIN_MINUTES, MAX_MINUTES = 1.0, 120.0
KNOWN_ZONES = range(1, 264)          # 264 « Unknown » et 265 « Outside of NYC » n'ont pas de géométrie
FEET_TO_KM = 0.3048006096 / 1000     # pied d'arpentage américain (projection NY State Plane)
SEED = 0

# Jours fériés fédéraux (OPM) de la période couverte par les données.
HOLIDAYS = {
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04",
    "2024-09-02", "2024-10-14", "2024-11-11", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19", "2025-07-04",
    "2025-09-01", "2025-10-13", "2025-11-11", "2025-11-27", "2025-12-25",   # pour le suivi en production (projet 21)
}
