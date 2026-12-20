#!/usr/bin/env bash
# Télécharge les jeux de données publics utilisés par les projets du portfolio.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW/m5"
source "$ROOT/scripts/telecharger.sh"   # reprise après coupure, fichiers jamais laissés incomplets

fetch() { telecharger "$1" "$2"; }

fetch https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv "$RAW/telco_churn.csv"
fetch https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv "$RAW/creditcard.csv"
for f in static.parquet target.parquet temporal.parquet calendar-holidays.txt; do
  fetch "https://nixtla-public.s3.amazonaws.com/m5/$f" "$RAW/m5/$f"
done

# Semaine 2 : fiches pratiques du ministère du Travail (DINUM / AgentPublic, Licence Ouverte Etalab 2.0)
mkdir -p "$RAW/travail_emploi"
fetch https://huggingface.co/api/datasets/AgentPublic/travail-emploi/parquet/latest/train/0.parquet "$RAW/travail_emploi/travail_emploi.parquet"

# Semaine 2 : reçus SROIE avec OCR ligne par ligne et étiquettes (ICDAR 2019, version publiée sous licence MIT)
mkdir -p "$RAW/sroie"
fetch https://huggingface.co/datasets/arvindrajan92/sroie_document_understanding/resolve/main/data/train-00000-of-00001-66201d4afd6b73ca.parquet "$RAW/sroie/sroie.parquet"

echo "Données prêtes dans $RAW"
