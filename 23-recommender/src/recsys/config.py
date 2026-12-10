"""Paramètres fixés avant les mesures : données, protocole d'évaluation, grilles des modèles."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("AMAZON_RAW", PROJECT.parent / "data" / "raw" / "amazon_2023"))
WORK = Path(os.environ.get("RECSYS_WORK", PROJECT / "work"))
REPORTS = Path(os.environ.get("RECSYS_REPORTS", PROJECT / "reports"))
CATEGORY = "Video_Games"

# Protocole : découpage temporel officiel d'Amazon Reviews 2023 (5-core, horodatage absolu).
#   choix des hyperparamètres : apprentissage sur train, mesure sur valid ;
#   mesure finale : réapprentissage sur train + valid, mesure sur test, une seule fois.
K = 10
N_BOOTSTRAP = 2000
SEED = 0

# Grilles (choix sur valid uniquement)
RECENT_DAYS = [30, 90, 180, 365]                 # popularité récente : fenêtre avant la fin de l'apprentissage
KNN_NEIGHBORS = [50, 100, 200, 400]
EASE_LAMBDA = [100.0, 300.0, 1000.0, 3000.0]
EASE_MAX_ITEMS = 12_000                           # articles les plus fréquents (matrice de Gram dense en float32)
HALF_LIVES = [2.0, 5.0, 20.0]                     # contenu : demi-vie du profil, en nombre d'achats
ALPHAS = [0.1, 0.25, 0.5, 0.75, 0.9]              # hybride : poids du contenu
BETAS = [0.1, 0.25, 0.5, 0.75]                    # tendance : poids de la popularité récente
# Ajouts après une première passe sur valid (le test n'avait pas été lu) : α = 0,9, car 0,75 était au
# bord de la grille ; la famille « tendance », car la popularité récente battait tous les modèles personnalisés.
