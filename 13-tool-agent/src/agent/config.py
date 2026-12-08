"""Configuration par variables d'environnement (mêmes conventions que les projets 07 à 12)."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-4b-instruct-2507-q4_k_m")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

TELCO_CSV = REPO_DIR / "data" / "raw" / "telco_churn.csv"
TELCO_DB = REPO_DIR / "data" / "processed" / "telco.duckdb"

DATA_DIR = PROJECT_DIR / "data"
WIKI_CACHE = DATA_DIR / "wiki_cache"          # réponses de l'API Wikipédia, rejouables
BENCHMARK = DATA_DIR / "benchmark.jsonl"      # questions + vérité terrain
RUNS_DIR = DATA_DIR / "runs"                  # traces d'exécution (reprenables)
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MAX_STEPS = 6              # appels au LLM au maximum par question
TOOL_OUTPUT_CHARS = 3000   # sortie d'outil tronquée avant d'être renvoyée au modèle
SQL_MAX_ROWS = 50
SQL_TIMEOUT_S = 10
