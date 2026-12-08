from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
RAW_PATH = REPO_DIR / "data" / "raw" / "sroie" / "sroie.parquet"
CACHE_DIR = PROJECT_DIR / "data" / "predictions"     # prédictions par méthode (jsonl reprenables)
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 2024
N_DEV = 30      # reçus réservés à la mise au point des prompts et des règles
N_TEST = 120    # reçus de test, jamais regardés pendant la mise au point
MAX_RETRIES = 2
FIELDS = ["company", "address", "date", "total"]
