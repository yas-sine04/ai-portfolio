from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
ADAPTER_DIR = REPO_DIR / "models_cache" / "ft" / "qwen2.5-0.5b-sroie-lora"
PRED_DIR = PROJECT_DIR / "data" / "predictions"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
J11_PRED_DIR = REPO_DIR / "10-structured-extraction" / "data" / "predictions"

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # 494 M paramètres : entraînable sur CPU avec LoRA
SEED = 0

# LoRA : on n'entraîne que des matrices de rang faible ajoutées aux projections d'attention et du MLP.
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
TRAIN = {"epochs": 2, "lr": 2e-4, "grad_accum": 8, "warmup_ratio": 0.06, "max_len": 1280, "weight_decay": 0.0}
N_FEWSHOT = 2
