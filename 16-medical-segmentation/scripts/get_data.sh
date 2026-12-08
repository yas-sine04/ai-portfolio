#!/usr/bin/env bash
# Télécharge Kvasir-SEG (1 000 images de coloscopie + masques de polypes, Simula Research Laboratory)
# depuis le miroir Hugging Face berkaytrhn/kvasir-seg. Licence : usage de recherche et d'enseignement
# (https://datasets.simula.no/kvasir-seg/) ; le jeu n'est pas redistribué ici (seules quelques images apparaissent dans les figures).
set -euo pipefail
cd "$(dirname "$0")/../.."
python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("berkaytrhn/kvasir-seg", repo_type="dataset", local_dir="data/raw/kvasir-seg", max_workers=4))
PY
echo "$(ls data/raw/kvasir-seg/Kvasir-SEG/images | wc -l) images"
