#!/usr/bin/env bash
# Télécharge BIRD Mini-Dev (CC BY-SA 4.0) : questions et prompts de référence depuis Hugging Face,
# bases SQLite depuis l'archive officielle. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/raw/bird
HF=https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main
mkdir -p "$DEST"
source ../scripts/telecharger.sh   # reprise après coupure, fichiers jamais laissés incomplets
telecharger "$HF/data/mini_dev_sqlite.jsonl" "$DEST/mini_dev_sqlite.jsonl"
telecharger "$HF/baseline_inference/mini_dev_sqlite.jsonl" "$DEST/baseline_prompts_sqlite.jsonl"
telecharger "$HF/baseline_inference/schemas/sqlite.json" "$DEST/schemas_sqlite.json"
if [ ! -d "$DEST/dev_databases" ]; then
  # Archive de 800 Mo gardée dans data/raw jusqu'à l'extraction : une coupure ne fait rien perdre.
  telecharger https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip "$DEST/minidev.zip"
  tmp=$(mktemp -d)
  unzip -q "$DEST/minidev.zip" 'minidev/MINIDEV/dev_databases/*' -d "$tmp"
  mv "$tmp/minidev/MINIDEV/dev_databases" "$DEST/"
  rm -rf "$tmp" "$DEST/minidev.zip"
fi
echo "BIRD Mini-Dev prêt dans $DEST"
