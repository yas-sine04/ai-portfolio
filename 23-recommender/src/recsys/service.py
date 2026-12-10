"""Service de recommandation : top-10 pour un joueur connu, nouveautés comprises (hybride EASE + contenu,
mélangé à la popularité récente), popularité récente pour un inconnu, jeux semblables à un jeu donné (contenu).

Les artefacts sont produits par `python -m recsys export` (dossier work/service/).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from fastapi import FastAPI, HTTPException

from .content import trend_prior

ARTIFACTS = Path(os.environ.get("RECSYS_ARTIFACTS", "/srv/artefacts"))


class Recommender:
    def __init__(self, d: Path):
        meta = json.loads((d / "meta.json").read_text())
        self.alpha, self.beta, self.k = meta["alpha"], meta["beta"], meta["k"]
        self.items = pd.read_parquet(d / "articles.parquet")              # item_id, titre (ordre des colonnes)
        self.users = pd.Index(pd.read_parquet(d / "utilisateurs.parquet")["user_id"])
        self.X = sp.load_npz(d / "historique.npz").tocsr()
        z = np.load(d / "modeles.npz")
        self.B, self.cols, self.E, self.P = z["B"], z["cols"], z["E"], z["P"]
        self.popular = z["popularite"]
        self.prior = trend_prior(self.popular)
        self.index = {i: n for n, i in enumerate(self.items["item_id"])}

    def _hybrid(self, u: int) -> np.ndarray:
        c = np.full(len(self.items), np.nan, dtype=np.float32)
        c[self.cols] = self.X[u][:, self.cols] @ self.B
        lo, hi = np.nanmin(c), np.nanmax(c)
        c = np.nan_to_num((c - lo) / (hi - lo + 1e-9), nan=0.0)
        return self.alpha * (self.E @ self.P[u]) + (1 - self.alpha) * c

    def _score(self, u: int) -> np.ndarray:
        return (1 - self.beta) * self._hybrid(u) + self.beta * self.prior

    def _top(self, scores: np.ndarray, exclude: np.ndarray, k: int) -> list[dict]:
        scores = scores.astype(np.float32).copy()
        scores[exclude] = -np.inf
        top = np.argsort(-scores)[:k]
        return [{"item_id": self.items["item_id"].iat[j], "titre": self.items["titre"].iat[j]} for j in top]

    def for_user(self, user_id: str, k: int) -> dict:
        if user_id not in self.users:
            return {"strategie": "popularité (joueur inconnu)",
                    "jeux": self._top(self.popular, np.array([], dtype=int), k)}
        u = self.users.get_loc(user_id)
        seen = self.X[u].indices
        return {"strategie": f"hybride EASE + contenu (α = {self.alpha:g}) + popularité récente (β = {self.beta:g})",
                "jeux": self._top(self._score(u), seen, k)}

    def similar(self, item_id: str, k: int) -> dict:
        if item_id not in self.index:
            raise KeyError(item_id)
        j = self.index[item_id]
        return {"jeu": self.items["titre"].iat[j], "semblables": self._top(self.E @ self.E[j], np.array([j]), k)}


def create_app(d: Path = ARTIFACTS) -> FastAPI:
    rec = Recommender(d)
    app = FastAPI(title="Recommandation de jeux vidéo")

    @app.get("/health")
    def health() -> dict:
        return {"statut": "ok", "joueurs": len(rec.users), "jeux": len(rec.items)}

    @app.get("/recommandations/{user_id}")
    def recommandations(user_id: str, k: int = 10) -> dict:
        return rec.for_user(user_id, max(1, min(k, 50)))

    @app.get("/semblables/{item_id}")
    def semblables(item_id: str, k: int = 10) -> dict:
        try:
            return rec.similar(item_id, max(1, min(k, 50)))
        except KeyError:
            raise HTTPException(404, "jeu inconnu") from None

    return app


if os.environ.get("RECSYS_ARTIFACTS"):
    app = create_app()
