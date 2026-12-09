"""Résumés extractifs de référence, à longueur égale à celle du résumé du LLM (ROUGE favorise les textes longs).

- lead : les premiers mots de la réunion ;
- textrank : les tours de parole les plus « centraux » (graphe de similarité TF-IDF, PageRank), remis
  dans l'ordre chronologique.
"""
from __future__ import annotations

import numpy as np

MIN_TURN_WORDS = 6     # les « okay », « yeah »… ne sont pas des phrases candidates


def _clean(turns: list[dict]) -> list[str]:
    return [" ".join(t["text"].split()) for t in turns if t["text"].strip()]


def lead(turns: list[dict], n_words: int) -> str:
    out, n = [], 0
    for txt in _clean(turns):
        if len(txt.split()) < MIN_TURN_WORDS:
            continue
        w = txt.split()
        out.append(" ".join(w[: n_words - n]))
        n += min(len(w), n_words - n)
        if n >= n_words:
            break
    return "\n".join(out)


def textrank(turns: list[dict], n_words: int, damping: float = 0.85, iters: int = 100) -> str:
    from sklearn.feature_extraction.text import TfidfVectorizer

    cands = [t for t in _clean(turns) if len(t.split()) >= MIN_TURN_WORDS]
    if not cands:
        return ""
    X = TfidfVectorizer(stop_words="english").fit_transform(cands)
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0.0)
    row = S.sum(1, keepdims=True)
    P = np.divide(S, row, out=np.full_like(S, 1.0 / len(cands)), where=row > 0)
    r = np.full(len(cands), 1.0 / len(cands))
    for _ in range(iters):
        r = (1 - damping) / len(cands) + damping * P.T @ r
    chosen, n = [], 0
    for i in np.argsort(-r):
        if n >= n_words:
            break
        chosen.append(i)
        n += len(cands[i].split())
    # une phrase par tour retenu (pour ROUGE-Lsum) en respectant le budget de mots
    out, k = [], 0
    for i in sorted(chosen):
        w = cands[i].split()
        take = w[: max(0, n_words - k)]
        if take:
            out.append(" ".join(take))
        k += len(take)
    return "\n".join(out)
