#!/usr/bin/env bash
# Télécharge « construction-safety » (Roboflow 100, CC BY 4.0) depuis le miroir Hugging Face
# LibreYOLO/construction-safety-gsnvb (étiquettes YOLO, découpage officiel 997 / 119 / 90 images).
set -euo pipefail
cd "$(dirname "$0")/../.."
python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("LibreYOLO/construction-safety-gsnvb", repo_type="dataset",
                        local_dir="data/raw/construction-safety", max_workers=4))
PY
for s in train valid test; do echo "$s : $(ls data/raw/construction-safety/$s/images | wc -l) images"; done
