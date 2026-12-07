from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR.parent / "data" / "raw" / "m5"
PROCESSED = PROJECT_DIR.parent / "data" / "processed" / "m5_store_dept_daily.parquet"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HORIZON = 28          # jours à prévoir (horizon de la compétition M5)
N_FOLDS = 3           # fenêtres de backtesting successives
SEASON = 7            # saisonnalité hebdomadaire
RANDOM_STATE = 42
