#!/usr/bin/env bash
# Démonstration sur la pile lancée (make up ingestion initialisation) : une semaine normale (mars 2024), puis deux
# semaines dégradées (décembre 2024, décembre 2025). Pour tenir en une heure : PLATEFORME_CARENCE_S=600 make up.
# Le client rejoue des courses réelles ; tout le reste est automatique :
# alerte Prometheus → Alertmanager → contrôleur → réentraînement → porte → promotion éventuelle → rechargement.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
NORMALE=${NORMALE:-2024-03-11}
DEGRADEE=${DEGRADEE:-2024-12-09}
DEGRADEE2=${DEGRADEE2:-2025-12-08}
debut=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "début : $debut"
$PY -m mlplatform charge --semaine "$NORMALE" --minutes "${MIN_NORMALE:-5}"
bascule=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "bascule vers $DEGRADEE : $bascule"
$PY -m mlplatform charge --semaine "$DEGRADEE" --minutes "${MIN_DEGRADEE:-18}"
bascule2=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "bascule vers $DEGRADEE2 : $bascule2"
$PY -m mlplatform charge --semaine "$DEGRADEE2" --minutes "${MIN_DEGRADEE2:-25}"
fin=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "fin : $fin"
$PY -m mlplatform chronologie --debut "$debut" --fin "$fin" --phase "semaine du ${NORMALE}=$debut" \
  --phase "semaine du ${DEGRADEE}=$bascule" --phase "semaine du ${DEGRADEE2}=$bascule2"
$PY -m mlplatform figures
