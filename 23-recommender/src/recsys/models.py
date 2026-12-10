"""Modèles collaboratifs : popularité (globale ou récente), ItemKNN (cosinus), EASE.

Interface commune : `fit(inter)` puis `score(users) -> matrice (len(users), n_articles)`.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .data import Interactions

DAY_MS = 86_400_000


class Popularity:
    """Nombre d'interactions par article, sur toute la période ou sur les `days` derniers jours."""

    def __init__(self, days: int | None = None):
        self.days = days

    def fit(self, inter: Interactions, **_) -> Popularity:
        f = inter.frame
        if self.days:
            f = f[f["timestamp"] >= inter.last_ts - self.days * DAY_MS]
        counts = np.bincount(f["i"], minlength=len(inter.items)).astype(np.float32)
        # départage par la popularité globale, pour ne jamais classer au hasard
        self.scores = counts + np.bincount(inter.frame["i"], minlength=len(inter.items)) / (len(inter.frame) + 1)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.scores, (len(users), len(self.scores))).copy()


class ItemKNN:
    """Similarité cosinus entre articles (co-occurrences), k voisins gardés par article."""

    def __init__(self, k: int = 100, block: int = 2048):
        self.k, self.block = k, block

    def fit(self, inter: Interactions, **_) -> ItemKNN:
        X = inter.X.tocsc().astype(np.float32)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel()) + 1e-9
        Xn = (X @ sp.diags(1.0 / norms)).tocsc()
        XnT = Xn.T.tocsr()
        n = X.shape[1]
        rows, cols, vals = [], [], []
        for s in range(0, n, self.block):
            sim = (XnT[s:s + self.block] @ Xn).toarray()
            idx = np.arange(s, min(s + self.block, n))
            sim[np.arange(len(idx)), idx] = 0.0                    # pas de similarité avec soi-même
            k = min(self.k, n - 1)
            top = np.argpartition(-sim, k, axis=1)[:, :k]
            v = np.take_along_axis(sim, top, axis=1)
            keep = v > 0
            rows.append(np.repeat(idx, k)[keep.ravel()])
            cols.append(top.ravel()[keep.ravel()])
            vals.append(v.ravel()[keep.ravel()])
        self.S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.X = inter.X
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.X[users] @ self.S.T).toarray()


class EASE:
    """Steck (2019) : B = I − P / diag(P), P = (XᵀX + λI)⁻¹, restreint aux `max_items` articles les plus fréquents."""

    def __init__(self, lam: float = 500.0, max_items: int = 12_000):
        self.lam, self.max_items = lam, max_items

    def fit(self, inter: Interactions, **_) -> EASE:
        counts = np.asarray(inter.X.sum(axis=0)).ravel()
        self.cols = np.sort(np.argsort(-counts)[:min(self.max_items, len(counts))])
        Xs = inter.X[:, self.cols].astype(np.float32)
        G = (Xs.T @ Xs).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        B[np.diag_indices_from(B)] = 0.0
        self.B = B.astype(np.float32)
        self.Xs, self.n = Xs.tocsr(), inter.X.shape[1]
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        out = np.full((len(users), self.n), -1e9, dtype=np.float32)    # articles hors du modèle : jamais devant
        out[:, self.cols] = self.Xs[users] @ self.B
        return out
