#!/usr/bin/env bash
# Lance un serveur LLM local compatible OpenAI (llama.cpp) avec Qwen3-4B-Instruct-2507 quantifié en 4 bits.
# ~2,5 Go à télécharger une fois ; tourne sur CPU (aucun GPU requis).
# Si la connexion coupe, relancer la commande : le téléchargement reprend là où il s'est arrêté, et le
# fichier n'est utilisé qu'une fois sa taille et son empreinte SHA-256 vérifiées.
# Usage : bash scripts/start_llm.sh [--download-only]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/telecharger.sh"
DIR="$ROOT/models_cache/gguf"
MODEL="${LLM_GGUF:-qwen3-4b-instruct-2507-q4_k_m.gguf}"
# Révision figée du dépôt Hugging Face : le fichier attendu (taille, empreinte) ne peut pas changer.
REVISION=a06e946bb6b655725eafa393f4a9745d460374c9
URL="${LLM_GGUF_URL:-https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/$REVISION/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
if [[ -z "${LLM_GGUF:-}${LLM_GGUF_URL:-}" ]]; then
  SHA256=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
  SIZE=2497281120
else  # autre modèle : contrôles facultatifs fournis par l'utilisateur
  SHA256="${LLM_GGUF_SHA256:-}"
  SIZE="${LLM_GGUF_SIZE:-}"
fi
mkdir -p "$DIR"
telecharger "$URL" "$DIR/$MODEL" "$SHA256" "$SIZE"
if [[ "${1:-}" == "--download-only" ]]; then echo "Modèle disponible : $DIR/$MODEL"; exit 0; fi
docker rm -f llm >/dev/null 2>&1 || true
docker run -d --name llm -p 8080:8080 -v "$DIR:/models" ghcr.io/ggml-org/llama.cpp:server \
  -m "/models/$MODEL" --alias "${MODEL%.gguf}" --host 0.0.0.0 --port 8080 -c 8192 -t "$(getconf _NPROCESSORS_ONLN)"
echo "Attente du serveur..."
until curl -sf --noproxy '*' http://127.0.0.1:8080/health >/dev/null; do
  if [[ "$(docker inspect -f '{{.State.Running}}' llm 2>/dev/null || true)" != "true" ]]; then
    echo "Le serveur s'est arrêté pendant le chargement du modèle. Fin de son journal :" >&2
    docker logs --tail 15 llm >&2 || true
    exit 1
  fi
  sleep 2
done
echo "LLM prêt sur http://127.0.0.1:8080/v1"
