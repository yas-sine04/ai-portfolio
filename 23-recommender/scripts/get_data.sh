#!/usr/bin/env bash
# Amazon Reviews 2023 (McAuley Lab), catégorie jeux vidéo : 5-core, découpage temporel officiel, métadonnées.
set -euo pipefail
RAW="$(cd "$(dirname "$0")/../.." && pwd)/data/raw/amazon_2023"
mkdir -p "$RAW"
BASE=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main
fetch() { if [[ -s "$2" ]]; then echo "ok   $2"; else echo "get  $2"; curl -fsSL "$1" -o "$2"; fi; }
for s in train valid test; do
  fetch "$BASE/benchmark/5core/timestamp_w_his/Video_Games.$s.csv" "$RAW/Video_Games.$s.csv"
done
fetch "$BASE/raw/meta_categories/meta_Video_Games.jsonl" "$RAW/meta_Video_Games.jsonl"
echo "Données prêtes dans $RAW"
