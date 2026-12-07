"""Reconstruction des documents à partir du jeu de données AgentPublic/travail-emploi.

La source fournit chaque fiche découpée en fenêtres de ~1 200 caractères coupées au milieu des phrases,
avec les intertitres collés au texte (« légitimes ?Les cas de démission… »). On recolle les fenêtres
dans l'ordre et on restaure les sauts de paragraphe avec une heuristique : une minuscule ou une
ponctuation immédiatement suivie d'une majuscule puis d'une minuscule, sans espace, marque une
frontière de paragraphe (« salarié.Il » → « salarié.\nIl »).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import DOCS_PATH, RAW_CORPUS

_GLUED = re.compile(r"([a-zà-ÿ0-9\.\?!;:»\)…])([A-ZÀ-Ý][a-zà-ÿ])")
_SPACES = re.compile(r"[ \t ]{2,}")


@dataclass
class Document:
    doc_id: str
    title: str
    url: str
    date: str
    text: str

    @property
    def n_chars(self) -> int:
        return len(self.text)


def restore_paragraphs(text: str) -> str:
    text = _GLUED.sub(r"\1\n\2", text)
    text = _SPACES.sub(" ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def rebuild_documents(df: pd.DataFrame) -> list[Document]:
    docs = []
    for doc_id, g in df.sort_values(["doc_id", "chunk_index"]).groupby("doc_id", sort=False):
        first = g.iloc[0]
        body = " ".join(t.strip() for t in g["text"] if isinstance(t, str))
        intro = first["introduction"] if isinstance(first["introduction"], str) else ""
        text = restore_paragraphs(f"{intro}\n{body}" if intro and intro[:80] not in body else body)
        docs.append(Document(str(doc_id), first["title"].strip(), first["url"], first["date"], text))
    return docs


def load_documents(raw: Path = RAW_CORPUS, cache: Path = DOCS_PATH, refresh: bool = False) -> list[Document]:
    if cache.exists() and not refresh:
        return [Document(**json.loads(line)) for line in cache.read_text().splitlines()]
    if not raw.exists():
        raise FileNotFoundError(f"{raw} introuvable. Lancez scripts/download_data.sh")
    df = pd.read_parquet(raw, columns=["doc_id", "chunk_index", "title", "url", "date", "introduction", "text"])
    docs = rebuild_documents(df)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(json.dumps(asdict(d), ensure_ascii=False) for d in docs))
    return docs
