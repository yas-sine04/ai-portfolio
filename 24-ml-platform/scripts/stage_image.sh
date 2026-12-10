#!/usr/bin/env bash
# Contexte de l'image (deploy/build) : code des projets 19 (taxi_eta), 20 (model_ci) et 24 (mlplatform).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dest="$here/deploy/build"
rm -rf "$dest" && mkdir -p "$dest/paquets"
cp "$here/deploy/requirements.txt" "$dest/"
for pair in taxi_eta:19-experiment-tracking model_ci:20-model-cicd mlplatform:24-ml-platform; do
  name="${pair%%:*}"; proj="$here/../${pair#*:}"
  mkdir -p "$dest/paquets/$name/src"
  cp "$proj/pyproject.toml" "$dest/paquets/$name/"
  cp -r "$proj/src/$name" "$dest/paquets/$name/src/"
done
find "$dest" -name "__pycache__" -prune -exec rm -rf {} +
echo "$dest"
