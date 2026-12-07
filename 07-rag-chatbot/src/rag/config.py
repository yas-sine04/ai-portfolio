import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
RAW_CORPUS = REPO_DIR / "data" / "raw" / "travail_emploi" / "travail_emploi.parquet"
PROCESSED_DIR = REPO_DIR / "data" / "processed" / "rag"
DOCS_PATH = PROCESSED_DIR / "documents.jsonl"
INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", PROCESSED_DIR / "qdrant"))
QDRANT_URL = os.getenv("QDRANT_URL")  # ex. http://qdrant:6333 ; sinon Qdrant embarqué dans INDEX_DIR
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
COLLECTION = "travail_emploi"
CHUNK_SIZE = 1000        # caractères (~250 tokens) : un passage = une idée, assez de contexte
CHUNK_OVERLAP = 150
TOP_K = 4

# LLM : n'importe quel serveur compatible OpenAI (llama.cpp local, OpenAI, Mistral, vLLM...)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-4b-instruct-2507-q4_k_m")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
