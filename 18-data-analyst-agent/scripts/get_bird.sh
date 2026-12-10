#!/usr/bin/env bash
# Télécharge BIRD Mini-Dev (CC BY-SA 4.0) : questions et prompts de référence depuis Hugging Face,
# bases SQLite depuis l'archive officielle. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=data/raw/bird
HF=https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main
mkdir -p "$DEST"
[ -f "$DEST/mini_dev_sqlite.jsonl" ] || curl -sfL -o "$DEST/mini_dev_sqlite.jsonl" "$HF/data/mini_dev_sqlite.jsonl"
[ -f "$DEST/baseline_prompts_sqlite.jsonl" ] || curl -sfL -o "$DEST/baseline_prompts_sqlite.jsonl" "$HF/baseline_inference/mini_dev_sqlite.jsonl"
[ -f "$DEST/schemas_sqlite.json" ] || curl -sfL -o "$DEST/schemas_sqlite.json" "$HF/baseline_inference/schemas/sqlite.json"
if [ ! -d "$DEST/dev_databases" ]; then
  tmp=$(mktemp -d)
  curl -sfL -o "$tmp/minidev.zip" https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
  unzip -q "$tmp/minidev.zip" 'minidev/MINIDEV/dev_databases/*' -d "$tmp"
  mv "$tmp/minidev/MINIDEV/dev_databases" "$DEST/"
  rm -rf "$tmp"
fi
echo "BIRD Mini-Dev prêt dans $DEST"
