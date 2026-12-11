"""Paramètres fixés avant les mesures : données, modèle, variantes optimisées, protocole de latence."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("ALLOCINE_RAW", PROJECT.parent / "data" / "raw" / "allocine"))
WORK = Path(os.environ.get("INFER_WORK", PROJECT / "work"))           # modèles exportés (non versionnés)
REPORTS = Path(os.environ.get("INFER_REPORTS", PROJECT / "reports"))

# Données : critiques de films Allociné (positif / négatif), découpage officiel
# sous-échantillon d'entraînement : 2 000 pas, environ 75 min sur 4 cœurs (sous la limite de 2 h d'une tâche)
TRAIN_N = int(os.environ.get("INFER_TRAIN_N", 32_000))
DEV_N = 2_000                                              # validation : choix et calibration, jamais le test
SEED = 0

# Modèle : DistilCamemBERT (6 couches, 68 M de paramètres), affiné sur la tâche
BASE_MODEL = "cmarkea/distilcamembert-base"
MAX_LEN = 256               # tokens à l'entraînement et pour la référence (86 % des critiques tiennent entières)
TRUNCATIONS = [128, 256, 512]   # troncatures évaluées à l'inférence, sur la validation
EPOCHS = 1
BATCH = 16
LR = 5e-5
WARMUP = 0.06

# Variantes comparées (même modèle affiné)
VARIANTS = {
    "pytorch-fp32": "PyTorch, poids FP32 (référence)",
    "onnx-fp32": "ONNX Runtime, graphe optimisé, FP32",
    "onnx-int8-dyn": "ONNX Runtime, quantification dynamique INT8 des poids",
    "onnx-int8-stat": "ONNX Runtime, quantification statique INT8 (QDQ), calibrée sur la validation",
}
CALIBRATION_N = 512         # critiques de validation pour la quantification statique

# Protocole de latence
WARMUP_CALLS = 30
LATENCY_CALLS = 1000        # requêtes à une critique, dans un ordre aléatoire fixe
BATCH_SIZES = [1, 32]
THREADS = [1, 4]

# Critère de choix fixé d'avance : parmi les couples (variante, troncature), le plus rapide (p95, une
# critique, 4 fils) dont l'exactitude n'est pas inférieure à celle de la référence (PyTorch FP32, 256 tokens)
# de plus de 0,5 point (borne basse de l'IC apparié sur la validation). Appliqué par `choisir` (choice.py).
NON_INFERIORITY = 0.005
