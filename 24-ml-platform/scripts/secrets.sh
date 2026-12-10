#!/usr/bin/env bash
# Génère deploy/.env et deploy/secrets/ (jamais versionnés). Ne remplace jamais des secrets existants.
set -euo pipefail
cd "$(dirname "$0")/../deploy"
umask 077
if [ -f .env ]; then echo "deploy/.env existe déjà : secrets conservés"; exit 0; fi
hex() { openssl rand -hex "$1"; }
{
  echo "GARAGE_RPC_SECRET=$(hex 32)"
  echo "GARAGE_ADMIN_TOKEN=$(hex 32)"
  echo "POSTGRES_PASSWORD=$(hex 24)"
  echo "GRAFANA_ADMIN_PASSWORD=$(hex 16)"
  echo "CONTROLEUR_JETON=$(hex 32)"
  echo "ALERTES_JETON=$(hex 32)"
  for k in INGESTION API PIPELINE MLFLOW; do       # clés S3 au format Garage (GK + 24 hex)
    echo "CLE_${k}_ID=GK$(hex 12)"
    echo "CLE_${k}_SECRET=$(hex 32)"
  done
} > .env
mkdir -p secrets
grep '^ALERTES_JETON=' .env | cut -d= -f2 | tr -d '\n' > secrets/alertes_jeton
chmod 644 secrets/alertes_jeton    # lu par Alertmanager (utilisateur nobody) ; le dossier reste en 700
echo "secrets générés dans deploy/.env et deploy/secrets/"
