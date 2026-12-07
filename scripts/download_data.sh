#!/usr/bin/env bash
# Télécharge les jeux de données publics utilisés par les projets du portfolio.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW/m5"

fetch() { # url dest
  if [[ -s "$2" ]]; then echo "ok   $2"; else echo "get  $2"; curl -fsSL "$1" -o "$2"; fi
}

fetch https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv "$RAW/telco_churn.csv"
fetch https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv "$RAW/creditcard.csv"
for f in static.parquet target.parquet temporal.parquet calendar-holidays.txt; do
  fetch "https://nixtla-public.s3.amazonaws.com/m5/$f" "$RAW/m5/$f"
done
echo "Données prêtes dans $RAW"
