import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
ANSWERS_PATH = DATA_DIR / "answers.jsonl"          # réponses des deux systèmes (cache reprenable)
JUDGMENTS_PATH = DATA_DIR / "judgments.jsonl"      # verdicts du LLM juge
ANNOTATIONS_PATH = DATA_DIR / "annotations.jsonl"  # annotations de référence pour valider le juge
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ADVRAG_METRICS = REPO_DIR / "08-advanced-rag" / "reports" / "metrics.json"

K = 4                      # extraits donnés au LLM, comme dans le projet 07
N_ANNOTATE = 40            # réponses annotées pour valider le juge
SEED = 7


def systems() -> dict[str, str]:
    """Les deux systèmes comparés : la configuration du projet 07 et la meilleure du projet 08
    (choisie sur la moitié dev du benchmark ; l'évaluation porte sur la moitié test)."""
    best = json.loads(ADVRAG_METRICS.read_text())["best_selected_on_dev"] if ADVRAG_METRICS.exists() else None
    return {"J07 dense": "recursive | dense", "J08 optimisé": best or "recursive | hybrid_rrf"}
