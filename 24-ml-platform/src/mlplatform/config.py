"""Paramètres de la plateforme. Les seuils de la porte et du déclenchement sont fixés ici, avant la démonstration.

Les adresses viennent de l'environnement : dans la pile Docker, MLflow, le stockage S3 et les clés de chaque
service sont injectés par docker-compose ; en local (tests, essais), tout tient dans work/.
"""
from __future__ import annotations

import os
from pathlib import Path

from model_ci import config as ci_config
from taxi_eta import config as tconfig

PROJECT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("PLATEFORME_WORK", PROJECT / "work"))
REPORTS = Path(os.environ.get("PLATEFORME_REPORTS", PROJECT / "reports"))
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{WORK / 'mlflow.db'}")
ARTIFACTS = WORK / "mlartifacts"                  # seulement avec le registre SQLite local (sinon : le serveur)

# Stockage objet : s3://<bucket> (Garage dans la pile, S3 en nuage) ou file://<dossier> (tests, essais locaux)
S3_ENDPOINT = os.environ.get("PLATEFORME_S3_ENDPOINT")             # vide : S3 d'AWS
LAKE_URI = os.environ.get("PLATEFORME_LAC", f"file://{WORK / 'stockage' / 'lac'}")
EVENTS_URI = os.environ.get("PLATEFORME_EVENEMENTS", f"file://{WORK / 'stockage' / 'evenements'}")
CACHE = Path(os.environ.get("PLATEFORME_CACHE", WORK / "cache"))   # mois du lac copiés pour l'entraînement

EXPERIMENT = "plateforme-duree-course"
MODEL_NAME = "duree-course-taxi"

# Le code des projets 19 et 20 lit ses données et écrit son registre selon ces valeurs.
tconfig.RAW = CACHE
ci_config.MODEL_NAME = MODEL_NAME

# Modèle initial : la recette du projet 20 (janvier-février 2024, 1,5 million de courses, graine 0)
BOOTSTRAP_START, BOOTSTRAP_END = "2024-01-01", "2024-03-01"
BOOTSTRAP_HOLDOUT = ("2024-03-04", "2024-03-11")    # première porte : semaine suivante, tirée du lac
REFERENCE_MONTH = "2024-01"                         # mois de référence du contrat de données (projet 20)
TRAIN_SAMPLE = int(os.environ.get("PLATEFORME_ECHANTILLON", 1_500_000))
HOLDOUT_SAMPLE = 50_000

# Réentraînement déclenché par une alerte
TRIGGER_ALERTS = {"TaxiPerformanceDegradee"}
RETRAIN_WEEKS = 8                 # fenêtre d'apprentissage : les 8 semaines qui précèdent la période évaluée
EVAL_DAYS = 7                     # porte : retours de production des 7 derniers jours (temps des courses)
MIN_EVAL_EVENTS = int(os.environ.get("PLATEFORME_MIN_RETOURS", 3000))
COOLDOWN_S = int(os.environ.get("PLATEFORME_CARENCE_S", 3600))   # délai minimal entre deux réentraînements

# Porte de promotion (en plus des contrôles de comportement, de schéma et de latence du projet 20)
GATE = {
    "n_bootstrap": 2000,
    "superiorite": True,              # réentraînement déclenché : le candidat doit faire mieux que le champion
    "bloc": "heure",                  # bootstrap apparié par heure de prise en charge (168 blocs sur 7 jours)
    "degradation_tranche_max": 0.10,  # aucun arrondissement de départ dégradé de plus de 10 %
    "tranche_min_courses": 300,
}

# Service
POLL_S = float(os.environ.get("PLATEFORME_INTERVALLE_S", 15))     # lecture de l'alias « champion »
FLUSH_S = float(os.environ.get("PLATEFORME_ECRITURE_S", 10))      # écriture des événements par lots
FLUSH_N = 5000
WINDOW_FEEDBACK = int(os.environ.get("FENETRE_RETOURS", 2000))
WINDOW_DRIFT = int(os.environ.get("FENETRE_DERIVE", 5000))
