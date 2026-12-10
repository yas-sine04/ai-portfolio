"""Modèle de contenu : chaque jeu est décrit par son texte (titre, catégories, éditeur, description),
encodé par multilingual-e5-small. Il peut recommander un jeu que personne n'a encore acheté.

Le profil d'un joueur est la moyenne des vecteurs de ses jeux, les plus récents pesant davantage.
"""
from __future__ import annotations

import ast
import json
import os

import numpy as np
import pandas as pd

from . import config
from .data import Interactions

ENCODER = "intfloat/multilingual-e5-small"


def _listish(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str) and v.startswith("["):
        try:
            return [str(x) for x in ast.literal_eval(v)]
        except (ValueError, SyntaxError):
            return [v]
    return [] if v in (None, "None", "") else [str(v)]


def item_text(d: dict) -> str:
    cats = [c for c in _listish(d.get("categories")) if c != "Video Games"]
    desc = " ".join(_listish(d.get("description")) + _listish(d.get("features")))
    parts = [d.get("title") or "", " / ".join(cats), d.get("store") or "", desc[:400]]
    return "passage: " + ". ".join(p for p in parts if p)


def metadata(items: set[str]) -> pd.DataFrame:
    """Titre et texte des jeux demandés, lus dans meta_Video_Games.jsonl (en cache dans work/)."""
    cache = config.WORK / "meta.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if items <= set(df["item_id"]):
            return df[df["item_id"].isin(items)].reset_index(drop=True)
    rows = []
    with open(config.RAW / f"meta_{config.CATEGORY}.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d["parent_asin"] in items:
                rows.append({"item_id": d["parent_asin"], "titre": d.get("title") or "", "texte": item_text(d)})
    df = pd.DataFrame(rows)
    config.WORK.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def encode(texts: list[str], batch: int = 64, max_len: int = 128) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("RECSYS_THREADS", 4)))
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).eval()
    order = np.argsort([len(t) for t in texts])
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(texts), batch):
            idx = order[s:s + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out[idx] = torch.nn.functional.normalize(v, dim=-1).numpy()
    return out


def embeddings(items: pd.Index) -> np.ndarray:
    """Vecteurs des jeux, dans l'ordre de `items` (zéro si un jeu n'a pas de métadonnées)."""
    cache = config.WORK / "embeddings.parquet"
    known = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["item_id", "vecteur"])
    missing = sorted(set(items) - set(known["item_id"]))
    if missing:
        meta = metadata(set(missing))
        vecs = encode(meta["texte"].tolist())
        known = pd.concat([known, pd.DataFrame({"item_id": meta["item_id"], "vecteur": list(vecs)})],
                          ignore_index=True)
        known.to_parquet(cache)
    lookup = dict(zip(known["item_id"], known["vecteur"], strict=True))
    dim = len(next(iter(lookup.values())))
    return np.stack([np.asarray(lookup.get(i, np.zeros(dim)), dtype=np.float32) for i in items])


class Content:
    """Score = cosinus entre le profil du joueur et chaque jeu ; demi-vie de `half_life` interactions."""

    def __init__(self, half_life: float = 5.0):
        self.half_life = half_life

    def fit(self, inter: Interactions, E: np.ndarray | None = None) -> Content:
        self.E = embeddings(inter.items) if E is None else E
        f = inter.frame.sort_values("timestamp")
        rank = f.groupby("u").cumcount(ascending=False).to_numpy()            # 0 = jeu le plus récent
        w = 0.5 ** (rank / self.half_life)
        n_users = len(inter.users)
        P = np.zeros((n_users, self.E.shape[1]), dtype=np.float32)
        np.add.at(P, f["u"].to_numpy(), self.E[f["i"].to_numpy()] * w[:, None].astype(np.float32))
        self.P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.P[users] @ self.E.T


class Hybrid:
    """α · contenu + (1 − α) · collaboratif normalisé par utilisateur (0 pour un jeu inconnu du collaboratif)."""

    def __init__(self, collab, content: Content, alpha: float = 0.5):
        self.collab, self.content, self.alpha = collab, content, alpha

    def fit(self, inter: Interactions) -> Hybrid:
        return self                                     # les deux modèles sont déjà appris

    def score(self, users: np.ndarray) -> np.ndarray:
        c = self.collab.score(users)
        c = np.where(c <= -1e8, np.nan, c)
        lo, hi = np.nanmin(c, axis=1, keepdims=True), np.nanmax(c, axis=1, keepdims=True)
        c = np.nan_to_num((c - lo) / (hi - lo + 1e-9), nan=0.0)
        return self.alpha * self.content.score(users) + (1 - self.alpha) * c


class Trend:
    """(1 − β) · modèle personnalisé + β · popularité récente (log des achats, ramenée à [0, 1]).

    La popularité récente est la meilleure référence sur ces données : elle sert d'a priori commun à tous les
    joueurs, que le modèle personnalisé réordonne.
    """

    def __init__(self, base, popularity, beta: float = 0.5):
        self.base, self.popularity, self.beta = base, popularity, beta

    def fit(self, inter: Interactions) -> Trend:
        return self                                     # les deux modèles sont déjà appris

    def prior(self) -> np.ndarray:
        return trend_prior(self.popularity.scores)

    def score(self, users: np.ndarray) -> np.ndarray:
        return (1 - self.beta) * self.base.score(users) + self.beta * self.prior()[None, :]


def trend_prior(popularity_scores: np.ndarray) -> np.ndarray:
    p = np.log1p(np.asarray(popularity_scores, dtype=np.float32))
    return p / (p.max() + 1e-9)
