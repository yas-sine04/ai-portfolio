#!/usr/bin/env bash
# Courses de taxis jaunes de New York (NYC TLC, données publiques) et carte officielle des zones.
set -euo pipefail
RAW="$(cd "$(dirname "$0")/../.." && pwd)/data/raw/nyc_taxi"
mkdir -p "$RAW"
BASE=https://d37ci6vzurychx.cloudfront.net
fetch() { if [[ -s "$2" ]]; then echo "ok   $2"; else echo "get  $2"; curl -fsSL "$1" -o "$2"; fi; }
for m in "${@:-2024-01 2024-02 2024-03}"; do
  for mm in $m; do fetch "$BASE/trip-data/yellow_tripdata_$mm.parquet" "$RAW/yellow_tripdata_$mm.parquet"; done
done
fetch "$BASE/misc/taxi_zones.zip" "$RAW/taxi_zones.zip"
fetch "$BASE/misc/taxi+_zone_lookup.csv" "$RAW/taxi_zone_lookup.csv"
[[ -d "$RAW/zones/taxi_zones" ]] || unzip -q -o "$RAW/taxi_zones.zip" -d "$RAW/zones"
echo "Données prêtes dans $RAW"
