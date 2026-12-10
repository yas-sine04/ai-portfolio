"""Chemins et réglages (variables d'environnement, mêmes conventions que les projets 07 à 17)."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
BIRD_DIR = DATA_DIR / "raw" / "bird"
BIRD_QUESTIONS = BIRD_DIR / "mini_dev_sqlite.jsonl"
DB_DIR = Path(os.getenv("ANALYST_DB_DIR", BIRD_DIR / "dev_databases"))
UPLOAD_DIR = Path(os.getenv("ANALYST_UPLOAD_DIR", DATA_DIR / "uploads"))
RUNS_DIR = DATA_DIR / "runs"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-4b-instruct-2507-q4_k_m")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

SQL_TIMEOUT_S = float(os.getenv("ANALYST_SQL_TIMEOUT_S", "20"))
MAX_ROWS = int(os.getenv("ANALYST_MAX_ROWS", "1000"))      # lignes rapatriées au plus
MAX_ATTEMPTS = int(os.getenv("ANALYST_MAX_ATTEMPTS", "3"))  # génération + 2 corrections
PROMPT_VERSION = os.getenv("ANALYST_PROMPT_VERSION", "v1")  # consignes de l'agent (agent.PROMPT_RULES)
