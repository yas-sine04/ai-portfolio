"""Configuration par variables d'environnement (12-factor) : le même code tourne en local et en conteneur."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = PROJECT_DIR.parent
# Configuration de production issue du benchmark du projet 08 : découpage fixe + hybride BM25/E5 + reranker
# MiniLM. Le reranker BGE-M3 n'y gagne que +2,7 points de hit@5 (non significatif, p = 0,10) pour une
# latence 9 fois plus élevée sur CPU (6,9 s contre 0,75 s par requête) : écarté pour un usage interactif.
RETRIEVER_SPEC = os.getenv("RETRIEVER_SPEC", "fixed_size | hybrid+mmarco-minilm")
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "350"))
USAGE_DB = Path(os.getenv("USAGE_DB", PROJECT_DIR / "data" / "usage.sqlite"))
# Coût indicatif pour un LLM hébergé (€ par million de tokens), afin d'estimer le coût d'un passage
# du local à une API : à ajuster selon le fournisseur. 0 = modèle local.
PRICE_IN = float(os.getenv("PRICE_PER_MTOK_IN", "0"))
PRICE_OUT = float(os.getenv("PRICE_PER_MTOK_OUT", "0"))
