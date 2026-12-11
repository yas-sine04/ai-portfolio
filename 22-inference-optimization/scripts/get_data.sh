#!/usr/bin/env bash
# Critiques de films Allociné (tblard/allocine sur Hugging Face, licence MIT), découpage officiel.
set -euo pipefail
RAW="$(cd "$(dirname "$0")/../.." && pwd)/data/raw/allocine"
mkdir -p "$RAW"
BASE=https://huggingface.co/datasets/tblard/allocine/resolve/main/allocine
for s in train validation test; do
  if [[ -s "$RAW/$s.parquet" ]]; then echo "ok   $s"; else echo "get  $s"; curl -fsSL "$BASE/$s-00000-of-00001.parquet" -o "$RAW/$s.parquet"; fi
done
echo "Données prêtes dans $RAW"
