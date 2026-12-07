#!/usr/bin/env bash
# Lance un serveur LLM local compatible OpenAI (llama.cpp) avec Qwen3-4B-Instruct-2507 quantifié en 4 bits.
# ~2,5 Go à télécharger une fois ; tourne sur CPU (aucun GPU requis).
# Usage : bash scripts/start_llm.sh [--download-only]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models_cache/gguf"
MODEL="${LLM_GGUF:-qwen3-4b-instruct-2507-q4_k_m.gguf}"
URL="${LLM_GGUF_URL:-https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
mkdir -p "$DIR"
[[ -s "$DIR/$MODEL" ]] || curl -fL "$URL" -o "$DIR/$MODEL"
if [[ "${1:-}" == "--download-only" ]]; then echo "Modèle disponible : $DIR/$MODEL"; exit 0; fi
docker rm -f llm >/dev/null 2>&1 || true
docker run -d --name llm -p 8080:8080 -v "$DIR:/models" ghcr.io/ggml-org/llama.cpp:server \
  -m "/models/$MODEL" --alias "${MODEL%.gguf}" --host 0.0.0.0 --port 8080 -c 8192 -t "$(nproc)"
echo "Attente du serveur..."
until curl -sf --noproxy '*' http://127.0.0.1:8080/health >/dev/null; do sleep 2; done
echo "LLM prêt sur http://127.0.0.1:8080/v1"
