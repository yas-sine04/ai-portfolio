from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
RAW_DIR = REPO_DIR / "data" / "raw" / "construction-safety"
DATA_YAML = PROJECT_DIR / "data" / "construction_safety.yaml"
MODELS_CACHE = REPO_DIR / "models_cache"
RUNS_DIR = PROJECT_DIR / "runs"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CLASSES = ["helmet", "no-helmet", "no-vest", "person", "vest"]
NOMS_FR = {"helmet": "casque", "no-helmet": "sans casque", "no-vest": "sans gilet", "person": "personne",
           "vest": "gilet"}
HELMET, NO_HELMET, NO_VEST, PERSON, VEST = range(5)
COCO_PERSON = 0
IMGSZ = 640
SEED = 0
