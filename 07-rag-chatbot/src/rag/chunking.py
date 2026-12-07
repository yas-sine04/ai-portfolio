"""Découpage récursif : on coupe d'abord aux paragraphes, puis aux phrases, puis aux mots,
pour que chaque passage reste lisible et autonome. Un recouvrement évite de perdre une
information à cheval sur deux passages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .corpus import Document

SEPARATORS = ["\n", r"(?<=[\.\?!;])\s+", r"\s+"]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    text: str
    position: int
    metadata: dict = field(default_factory=dict)

    def for_embedding(self) -> str:
        # Le titre de la fiche est ajouté au passage : « 3 mois » n'a de sens que si l'on sait
        # qu'il s'agit du préavis de démission.
        return f"{self.title}\n{self.text}"


def _split(text: str, size: int, level: int = 0) -> list[str]:
    if len(text) <= size or level >= len(SEPARATORS):
        return [text] if len(text) <= size else [text[i:i + size] for i in range(0, len(text), size)]
    parts = [p for p in re.split(SEPARATORS[level], text) if p.strip()]
    out = []
    for p in parts:
        out.extend(_split(p, size, level + 1) if len(p) > size else [p])
    return out


def recursive_split(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Regroupe les unités (paragraphes/phrases) jusqu'à `size` caractères, avec recouvrement."""
    if overlap >= size:
        raise ValueError("overlap doit être < size")
    units = _split(text, size)
    chunks, current = [], ""
    for u in units:
        sep = "\n" if current else ""
        if len(current) + len(sep) + len(u) <= size:
            current += sep + u
            continue
        if current:
            chunks.append(current)
            # recouvrement : on reprend la fin du passage précédent, en coupant sur un espace
            tail = current[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = (tail + "\n" + u) if tail and len(tail) + 1 + len(u) <= size else u
        else:
            current = u
    if current:
        chunks.append(current)
    return chunks


def chunk_documents(docs: list[Document], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    chunks = []
    for d in docs:
        for i, t in enumerate(recursive_split(d.text, size, overlap)):
            chunks.append(Chunk(f"{d.doc_id}-{i}", d.doc_id, d.title, d.url, t, i))
    return chunks
