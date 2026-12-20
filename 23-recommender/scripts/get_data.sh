#!/usr/bin/env bash
# Amazon Reviews 2023 (McAuley Lab), catégorie jeux vidéo : 5-core, découpage temporel officiel, métadonnées.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$REPO/data/raw/amazon_2023"
mkdir -p "$RAW"
source "$REPO/scripts/telecharger.sh"   # reprise après coupure, fichiers jamais laissés incomplets
BASE=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main
fetch() { telecharger "$1" "$2"; }
for s in train valid test; do
  fetch "$BASE/benchmark/5core/timestamp_w_his/Video_Games.$s.csv" "$RAW/Video_Games.$s.csv"
done
fetch "$BASE/raw/meta_categories/meta_Video_Games.jsonl" "$RAW/meta_Video_Games.jsonl"
echo "Données prêtes dans $RAW"
