"""Classement top-K, Recall@K et NDCG@K par utilisateur, intervalles par bootstrap d'utilisateurs."""
from __future__ import annotations

import numpy as np

from .data import Interactions, Targets


def top_k(model, inter: Interactions, users: np.ndarray, k: int, batch: int = 2048) -> np.ndarray:
    """Les k meilleurs articles de chaque utilisateur, hors articles déjà vus."""
    out = np.empty((len(users), k), dtype=np.int64)
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        scores = np.asarray(model.score(u), dtype=np.float32)
        seen = inter.X[u]
        scores[np.repeat(np.arange(len(u)), np.diff(seen.indptr)), seen.indices] = -np.inf
        part = np.argpartition(-scores, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
        out[s:s + batch] = np.take_along_axis(part, order, axis=1)
    return out


def per_user(recs: np.ndarray, tg: Targets, k: int) -> dict[str, np.ndarray]:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    recall, ndcg, hit = np.empty(len(recs)), np.empty(len(recs)), np.empty(len(recs))
    for n, (r, t) in enumerate(zip(recs, tg.items, strict=True)):
        rel = np.isin(r[:k], t)
        recall[n] = rel.sum() / min(len(t), k)
        ndcg[n] = (rel * discounts).sum() / discounts[:min(len(t), k)].sum()
        hit[n] = rel.any()
    return {"recall": recall, "ndcg": ndcg, "hit": hit}


def bootstrap(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Moyenne de a − b sur les mêmes utilisateurs, intervalle par bootstrap apparié."""
    d = a - b
    lo, hi = bootstrap(d, n, seed)
    return {"difference": float(d.mean()), "ic_bas": lo, "ic_haut": hi}


def coverage(recs: np.ndarray, n_items: int) -> float:
    return float(len(np.unique(recs)) / n_items)
