from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_DIR.parent / "data" / "raw" / "creditcard.csv"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "Class"
RANDOM_STATE = 42

# Découpage temporel (la colonne Time couvre 48 h) : on entraîne sur le passé,
# on choisit le seuil sur la période suivante, on évalue sur la toute fin.
TRAIN_FRAC, VALID_FRAC = 0.6, 0.2

# Coûts métier : une fraude non détectée coûte son montant (+ frais de traitement),
# une alerte coûte une vérification manuelle par un analyste.
REVIEW_COST = 5.0          # € par alerte examinée
CHARGEBACK_FEE = 15.0      # € de frais fixes par fraude non détectée
