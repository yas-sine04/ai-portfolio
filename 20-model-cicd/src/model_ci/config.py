"""Fenêtres de données, configuration du modèle et seuils de la porte de promotion.

Tous les seuils sont fixés ici, avant de lancer le moindre scénario : la porte ne s'ajuste pas aux résultats.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("MODEL_CI_OUT", PROJECT / "ci_out"))
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT / 'mlflow.db'}")
ARTIFACTS = Path(os.environ.get("MODEL_CI_ARTIFACTS", PROJECT / "mlartifacts"))
EXPERIMENT = "ci-duree-course-taxi"
MODEL_NAME = "duree-course-taxi-ci"

# Fenêtres par défaut : le champion initial apprend sur janvier-février, le candidat du mois suivant sur
# février-mars, et la porte compare les deux sur avril, que ni l'un ni l'autre n'a vu.
BOOTSTRAP_MONTHS = ["2024-01", "2024-02"]
CANDIDATE_MONTHS = ["2024-02", "2024-03"]
GATE_MONTH = "2024-04"
REFERENCE_MONTH = "2024-01"          # mois de référence du contrat de données

# Configuration du modèle : celle choisie sur la validation du projet 19 (reports/selection.json).
# La CI réentraîne une configuration connue ; la recherche d'hyperparamètres n'est pas son rôle.
OBJECTIVE = "l2_log"
PARAMS = {"learning_rate": 0.02139941757347016, "num_leaves": 363, "min_data_in_leaf": 116,
          "feature_fraction": 0.6969121881917131, "bagging_fraction": 0.7636624869187492,
          "lambda_l2": 0.8703317092383835, "cat_smooth": 42.28738938623529, "bagging_freq": 1}
NUM_BOOST_ROUND = 1095
TRAIN_SAMPLE = int(os.environ.get("MODEL_CI_TRAIN_SAMPLE", 1_500_000))   # échantillon pour tenir dans une CI

# Contrat de données (mois brut TLC)
DATA_CONTRACT = {
    "colonnes": {"tpep_pickup_datetime": "datetime", "tpep_dropoff_datetime": "datetime",
                 "PULocationID": "integer", "DOLocationID": "integer", "passenger_count": "number"},
    "volume_relatif_min": 0.6,          # par rapport au mois de référence
    "volume_relatif_max": 1.6,
    "part_duree_valide_min": 0.95,      # durée entre 1 et 120 min
    "part_zones_connues_min": 0.97,
    "part_dans_le_mois_min": 0.999,
    "part_zones_manquantes_max": 0.001,
    "ecart_mediane_duree_max": 0.25,    # écart relatif de la durée médiane au mois de référence
    "psi_max": 0.25,                    # PSI : durée, heure de prise en charge, zones de départ et d'arrivée
}

# Porte de promotion
GATE_SAMPLE = int(os.environ.get("MODEL_CI_GATE_SAMPLE", 500_000))   # courses du mois tirées une fois (graine 0)
GATE_VERSION = "v2"
GATE = {
    "marge_non_inferiorite_min": 0.05,  # le candidat peut être au plus 0,05 min moins bon (borne haute de l'IC)
    "n_bootstrap": 2000,
    "degradation_tranche_max": 0.10,    # aucune tranche (arrondissement de départ) ne se dégrade de plus de 10 %
    "tranche_min_courses": 5000,
    "pointe_sup_nuit_min": 0.95,        # part des trajets prédits plus longs à 17 h 30 en semaine qu'à 4 h
    "spearman_distance_min": 0.80,      # corrélation de rang entre distance des centroïdes et durée prédite
    "passagers_ecart_max_min": 1.0,     # écart toléré quand on passe de 1 à 2 passagers
    # Porte v2 : chaque propriété du candidat ne doit pas reculer de plus de cette tolérance par rapport au champion.
    # (La porte v1 imposait en plus « ≥ 99 % » pour les passagers : seuil mal calibré, voir README.)
    "tolerance_comportement": {"pointe": 0.02, "spearman": 0.05, "passagers": 0.02},
    "latence_p95_ms_max": 50.0,         # une requête unitaire, modèle chargé
}
