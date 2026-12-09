"""Chemins et réglages (surchargeables par variables d'environnement)."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
AMI_HF_DIR = RAW_DIR / "ami_hf"                                  # parquets diarizers-community/ami (ihm)
AMI_MANUAL_DIR = RAW_DIR / "ami_annotations" / "manual"           # annotations officielles AMI 1.6.2
AUDIO_DIR = DATA_DIR / "audio"                                    # réunions extraites (FLAC 16 kHz)
REF_DIR = DATA_DIR / "references"                                 # références JSON (mots, tours, résumés)
CACHE_DIR = DATA_DIR / "cache"                                    # transcriptions, embeddings, résumés
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODELS_DIR = Path(os.getenv("MEETING_MODELS_DIR", REPO_DIR / "models_cache"))
WHISPER_DIR = MODELS_DIR / "whisper"
WESPEAKER_ONNX = MODELS_DIR / "wespeaker" / "voxceleb_resnet34_LM.onnx"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
THREADS = int(os.getenv("MEETING_THREADS", "4"))

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-4b-instruct-2507-q4_k_m")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_CONTEXT_TOKENS = int(os.getenv("LLM_CONTEXT_TOKENS", "8192"))

SR = 16000

# Découpage officiel AMI (partition « full-corpus ») : réunions de développement et de test.
DEV_MEETINGS = [f"ES2011{x}" for x in "abcd"] + [f"IS1008{x}" for x in "abcd"] + [f"TS3004{x}" for x in "abcd"] \
    + ["IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011"]
TEST_MEETINGS = [f"ES2004{x}" for x in "abcd"] + [f"IS1009{x}" for x in "abcd"] + [f"TS3003{x}" for x in "abcd"] \
    + [f"EN2002{x}" for x in "abcd"]
