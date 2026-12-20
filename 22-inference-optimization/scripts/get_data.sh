#!/usr/bin/env bash
# Critiques de films Allociné (tblard/allocine sur Hugging Face, licence MIT), découpage officiel.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$REPO/data/raw/allocine"
mkdir -p "$RAW"
source "$REPO/scripts/telecharger.sh"   # reprise après coupure, fichiers jamais laissés incomplets
BASE=https://huggingface.co/datasets/tblard/allocine/resolve/main/allocine
for s in train validation test; do
  telecharger "$BASE/$s-00000-of-00001.parquet" "$RAW/$s.parquet"
done
echo "Données prêtes dans $RAW"
