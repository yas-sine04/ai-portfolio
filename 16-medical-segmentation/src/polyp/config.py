from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
RAW_DIR = REPO_DIR / "data" / "raw" / "kvasir-seg" / "Kvasir-SEG"
CACHE = REPO_DIR / "data" / "processed" / "kvasir_256.npz"
SPLIT_FILE = PROJECT_DIR / "data" / "split.json"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SIZE = 256
SEED = 0
N_VAL, N_TEST = 150, 150
