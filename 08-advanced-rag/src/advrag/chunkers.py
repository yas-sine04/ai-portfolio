"""Trois stratégies de découpage qui conservent la position (début, fin) de chaque passage dans le
document. Les positions permettent de mesurer objectivement si un passage récupéré contient la
réponse, quelle que soit la stratégie de découpage."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag.corpus import Document

_SENTENCE_END = re.compile(r"(?<=[\.\?!;])\s+")


@dataclass(frozen=True)
class Span:
    doc_id: str
    title: str
    url: str
    start: int
    end: int
    text: str            # texte indexé (peut contenir un préfixe de section)
    section: str = ""

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}:{self.start}-{self.end}"


def _units(text: str, start: int, end: int, size: int) -> list[tuple[int, int]]:
    """Unités atomiques [début, fin) : paragraphes, puis phrases, puis fenêtres si nécessaire."""
    out = []
    for m in re.finditer(r"[^\n]+", text[start:end]):
        ps, pe = start + m.start(), start + m.end()
        if pe - ps <= size:
            out.append((ps, pe))
            continue
        cur = ps
        for sm in _SENTENCE_END.finditer(text, ps, pe):
            if sm.start() > cur:
                out.append((cur, sm.start()))
            cur = sm.end()
        if cur < pe:
            out.append((cur, pe))
    final = []
    for s, e in out:   # phrase encore trop longue : coupe dure
        final.extend((i, min(i + size, e)) for i in range(s, e, size)) if e - s > size else final.append((s, e))
    return final


def _pack(units: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Regroupe des unités consécutives jusqu'à `size` caractères ; le passage suivant recommence à
    la première unité qui débute dans les `overlap` derniers caractères."""
    spans, i = [], 0
    while i < len(units):
        j = i
        while j + 1 < len(units) and units[j + 1][1] - units[i][0] <= size:
            j += 1
        spans.append((units[i][0], units[j][1]))
        if j + 1 >= len(units):
            break
        # passage suivant : première unité (après i) qui commence dans les `overlap` derniers caractères
        nxt = next((k for k in range(i + 1, j + 1) if units[j][1] - units[k][0] <= overlap), j + 1)
        i = nxt
    return spans


def fixed_size(doc: Document, size: int = 1000, overlap: int = 150) -> list[Span]:
    """Fenêtres de taille fixe (calées sur des espaces), sans tenir compte de la structure."""
    t, out, s = doc.text, [], 0
    while s < len(t):
        e = min(s + size, len(t))
        if e < len(t) and " " in t[s:e]:
            e = s + t[s:e].rfind(" ")
        out.append(Span(doc.doc_id, doc.title, doc.url, s, e, t[s:e].strip()))
        if e >= len(t):
            break
        s = max(e - overlap, s + 1)
        if t[s - 1] != " " and " " in t[s:e]:
            s = s + t[s:e].find(" ") + 1
    return out


def recursive(doc: Document, size: int = 1000, overlap: int = 150) -> list[Span]:
    """Paragraphes puis phrases, regroupés jusqu'à `size` (équivalent du projet 07, avec positions)."""
    return [Span(doc.doc_id, doc.title, doc.url, s, e, doc.text[s:e])
            for s, e in _pack(_units(doc.text, 0, len(doc.text), size), size, overlap)]


def is_heading(line: str) -> bool:
    """Intertitre probable des fiches : ligne courte, sans ponctuation finale ou finissant par « ? »."""
    line = line.strip()
    return 3 <= len(line) <= 110 and (line.endswith("?") or not re.search(r"[\.;:,»\)]$", line)) \
        and line[0].isupper() and len(line.split()) <= 16


def merge_small_sections(sections: list[tuple[int, int, str]], min_chars: int) -> list[tuple[int, int, str]]:
    """Fusionne une section trop courte avec la suivante ; les intertitres sont conservés tous les deux
    (« A · B », tronqué à 150 caractères) pour que le préfixe décrive bien tout le passage.

    L'heuristique d'intertitres prend parfois des éléments de liste pour des titres (« Un mois maximum
    pour les contrats de plus de six mois ») : sans fusion, on obtient des passages de quelques mots,
    vides de sens une fois isolés.
    """
    merged: list[tuple[int, int, str]] = []
    for s, e, title in sections:
        if merged and merged[-1][1] - merged[-1][0] < min_chars:
            ps, _, ptitle = merged.pop()
            merged.append((ps, e, _join_titles(ptitle, title)))
        else:
            merged.append((s, e, title))
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < min_chars:  # dernière section trop courte
        _, e, _ = merged.pop()
        ps, _, ptitle = merged.pop()
        merged.append((ps, e, ptitle))
    return merged


def _join_titles(a: str, b: str) -> str:
    if not a or not b or a == b:
        return a or b
    return f"{a} · {b}"[:150]


def by_heading(doc: Document, size: int = 1000, overlap: int = 150) -> list[Span]:
    """Découpe par sections (intertitres), puis récursivement dans chaque section ; chaque passage
    est préfixé par l'intertitre de sa section pour garder le contexte."""
    t = doc.text
    lines = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", t)]
    sections, cur_start, cur_title = [], 0, ""
    for s, e in lines:
        if is_heading(t[s:e]) and s > cur_start:
            sections.append((cur_start, s, cur_title))
            cur_start, cur_title = s, t[s:e].strip()
        elif is_heading(t[s:e]) and s == cur_start:
            cur_title = t[s:e].strip()
    sections.append((cur_start, len(t), cur_title))
    sections = merge_small_sections(sections, min_chars=size // 3)
    out = []
    for s, e, title in sections:
        for ps, pe in _pack(_units(t, s, e, size), size, overlap):
            body = t[ps:pe]
            prefix = f"{title}\n" if title and not body.startswith(title) else ""
            out.append(Span(doc.doc_id, doc.title, doc.url, ps, pe, prefix + body, title))
    return out


STRATEGIES = {"fixed_size": fixed_size, "recursive": recursive, "by_heading": by_heading}


def chunk_corpus(docs: list[Document], strategy: str, size: int = 1000, overlap: int = 150) -> list[Span]:
    fn = STRATEGIES[strategy]
    return [sp for d in docs for sp in fn(d, size, overlap)]
