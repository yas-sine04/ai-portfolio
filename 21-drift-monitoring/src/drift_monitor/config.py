"""Paramètres du suivi. Toutes les règles d'alerte et les politiques sont fixées ici avant le rejeu."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
REPORTS = Path(os.environ.get("DRIFT_REPORTS", PROJECT / "reports"))
WORK = Path(os.environ.get("DRIFT_WORK", PROJECT / "work"))            # registre MLflow, caches (non versionnés)
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{WORK / 'mlflow.db'}")

# Modèle surveillé : le champion de départ du projet 20 (janvier-février 2024, 1,5 million de courses, graine 0)
CHAMPION_MONTHS = ["2024-01", "2024-02"]
TRAIN_SAMPLE = int(os.environ.get("DRIFT_TRAIN_SAMPLE", 1_500_000))
EXPERIMENT = "suivi-duree-course-taxi"
MODEL_NAME = "duree-course-taxi-suivi"

# Référence de la dérive : mars 2024, premier mois après l'entraînement, où la performance est connue
REFERENCE_MONTH = "2024-03"
REFERENCE_SAMPLE = 50_000
# Semaines de contrôle (dans le mois de référence) : bruit de fond des mesures de dérive
CONTROL_START, CONTROL_END = pd.Timestamp("2024-03-04"), pd.Timestamp("2024-03-31")
# Rejeu : 91 semaines du lundi 1er avril 2024 au dimanche 28 décembre 2025
REPLAY_START, REPLAY_END = pd.Timestamp("2024-04-01"), pd.Timestamp("2025-12-28")
WEEK_SAMPLE = int(os.environ.get("DRIFT_WEEK_SAMPLE", 50_000))
CONGESTION_PRICING = pd.Timestamp("2025-01-05")    # péage urbain de Manhattan au sud de la 60e rue

# Colonnes surveillées : uniquement ce que le service reçoit, plus deux grandeurs dérivées lisibles
NUMERICAL = ["heure", "distance_km"]
CATEGORICAL = ["jour_semaine", "zone_depart", "zone_arrivee", "passagers"]

# Règles d'alerte (fixées avant le rejeu)
ALERTS = {
    "performance_ratio": 1.10,      # MAE de la semaine ≥ 110 % de la MAE de référence (mars 2024)
    "drift_share": 0.5,             # Evidently : au moins la moitié des colonnes d'entrée en dérive
    "drift_threshold": 0.1,         # seuil par colonne : Wasserstein normalisée ou Jensen-Shannon (défaut Evidently)
    "prediction_drift": 0.1,        # dérive des prédictions (Wasserstein normalisée)
}

# Politiques de réentraînement comparées sur le rejeu
POLICIES = {
    "jamais": "le champion de départ reste en service",
    "mensuelle": "au début de chaque mois, réentraînement sur les deux mois précédents",
    "alerte-performance": "après une semaine en alerte de performance, réentraînement sur les 8 dernières semaines",
    "alerte-derive": "après une semaine en alerte de dérive des entrées, réentraînement sur les 8 dernières semaines",
}
RETRAIN_WEEKS = 8                   # fenêtre des réentraînements déclenchés
COOLDOWN_WEEKS = 4                  # pas deux réentraînements déclenchés à moins de 4 semaines d'intervalle
N_BOOTSTRAP = 2000
