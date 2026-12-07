from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
RAW_DATA = REPO_DIR / "data" / "raw" / "telco_churn.csv"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "churn"
ID_COL = "customer_id"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Hypothèses business de la campagne de rétention (modifiables).
# Un client qui part fait perdre ~12 mois de facture moyenne ; l'offre coûte 100 $.
# On suppose que l'offre retient 35 % des churners contactés.
CUSTOMER_VALUE_MONTHS = 12
RETENTION_OFFER_COST = 100.0
RETENTION_SUCCESS_RATE = 0.35
