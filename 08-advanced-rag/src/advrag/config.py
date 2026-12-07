from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
CACHE_DIR = REPO_DIR / "data" / "processed" / "advrag"
QUESTIONS_PATH = PROJECT_DIR / "data" / "questions.jsonl"
HANDWRITTEN_PATH = REPO_DIR / "07-rag-chatbot" / "data" / "demo_questions.json"
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RERANKERS = {
    "mmarco-minilm": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",   # 118 M paramètres, multilingue
    "bge-reranker-m3": "BAAI/bge-reranker-v2-m3",                    # 568 M paramètres, multilingue
}
# MiniLM est évalué sur les 3 découpages. BGE-M3, ~9 fois plus lent sur CPU (advrag.probe_latency),
# n'est évalué que sur le meilleur découpage, choisi sur la moitié dev avec MiniLM.
BENCHMARK_RERANKERS = ["mmarco-minilm"]
HEAVY_RERANKER = "bge-reranker-m3"
RRF_K = 60            # constante standard de Reciprocal Rank Fusion (Cormack et al., 2009)
RERANK_CANDIDATES = 20
SEED = 42
