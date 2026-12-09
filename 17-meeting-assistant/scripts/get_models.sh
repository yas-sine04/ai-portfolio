#!/usr/bin/env bash
# Modèles locaux (CPU) : empreintes vocales WeSpeaker ResNet34 (VoxCeleb, CC BY 4.0, ONNX) et Whisper
# via faster-whisper (CTranslate2, int8). Le VAD Silero est fourni avec faster-whisper. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DIR="${MEETING_MODELS_DIR:-$ROOT/models_cache}"
mkdir -p "$DIR/wespeaker"
WS=https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main
for f in voxceleb_resnet34_LM.onnx config.yaml; do
  [ -s "$DIR/wespeaker/$f" ] || curl -sfL -o "$DIR/wespeaker/$f" "$WS/$f"
done
echo "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068  $DIR/wespeaker/voxceleb_resnet34_LM.onnx" | sha256sum -c -
# Whisper : téléchargé dans $DIR/whisper (sinon au premier usage depuis Systran/faster-whisper-*)
python - "$DIR/whisper" "${WHISPER_MODEL:-small}" <<'PY'
import sys
from huggingface_hub import snapshot_download
dest, name = sys.argv[1], sys.argv[2]
snapshot_download(f"Systran/faster-whisper-{name}", local_dir=f"{dest}/faster-whisper-{name}")
print("Whisper", name, "prêt")
PY
