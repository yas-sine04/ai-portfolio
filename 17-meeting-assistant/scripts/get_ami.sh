#!/usr/bin/env bash
# Corpus AMI (CC BY 4.0) : mélange des micros-casques des réunions de dev et de test (parquets
# diarizers-community/ami sur Hugging Face) et annotations manuelles officielles 1.6.2. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../scripts/telecharger.sh   # reprise après coupure, fichiers jamais laissés incomplets
HF=https://huggingface.co/datasets/diarizers-community/ami/resolve/main/ihm
mkdir -p data/raw/ami_hf data/raw/ami_annotations
for split in test validation; do
  for i in 0 1 2; do
    telecharger "$HF/${split}-0000$i-of-00003.parquet" "data/raw/ami_hf/ihm_${split}_$i.parquet"
  done
done
z=data/raw/ami_annotations/ami_public_manual_1.6.2.zip
telecharger https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip "$z"
[ -d data/raw/ami_annotations/manual ] || unzip -q "$z" -d data/raw/ami_annotations/manual
echo "AMI prêt dans data/raw"
