"""Interactions Amazon (jeux vidéo, 5-core) : découpage temporel, index des utilisateurs et des articles,
ensembles d'évaluation.

Une interaction est un avis laissé sur un produit, donc un achat ou un usage : on la traite comme un
signal implicite positif, quelle que soit la note.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config

COLUMNS = ["user_id", "parent_asin", "rating", "timestamp"]


@lru_cache(maxsize=3)
def split(name: str) -> pd.DataFrame:
    df = pd.read_csv(config.RAW / f"{config.CATEGORY}.{name}.csv", usecols=COLUMNS)
    return df.rename(columns={"parent_asin": "item_id"})


def stage(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(apprentissage, cible) : « valid » apprend sur train ; « test » apprend sur train + valid."""
    if name == "valid":
        return split("train"), split("valid")
    if name == "test":
        return pd.concat([split("train"), split("valid")], ignore_index=True), split("test")
    raise ValueError(name)


@dataclass
class Interactions:
    users: pd.Index                 # identifiant -> ligne
    items: pd.Index                 # identifiant -> colonne
    X: sp.csr_matrix                # utilisateurs × articles, binaire
    last_ts: int                    # dernier horodatage de l'apprentissage (ms)
    frame: pd.DataFrame             # interactions avec index entiers (u, i, timestamp)

    @classmethod
    def build(cls, df: pd.DataFrame, extra_items: list[str] | None = None) -> Interactions:
        """`extra_items` : jeux du catalogue sans interaction à l'apprentissage (colonnes vides, à la fin)."""
        df = df.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="last")
        seen = df["item_id"].unique()
        extra = [] if extra_items is None else sorted(set(extra_items) - set(seen))
        users, items = pd.Index(df["user_id"].unique()), pd.Index(list(seen) + extra)
        u, i = users.get_indexer(df["user_id"]), items.get_indexer(df["item_id"])
        X = sp.csr_matrix((np.ones(len(df), dtype=np.float32), (u, i)), shape=(len(users), len(items)))
        frame = pd.DataFrame({"u": u, "i": i, "timestamp": df["timestamp"].to_numpy()})
        return cls(users, items, X, int(df["timestamp"].max()), frame)


@dataclass
class Targets:
    users: np.ndarray               # lignes des utilisateurs évalués
    items: list[np.ndarray]         # pour chacun, colonnes des articles à retrouver
    stats: dict


def new_items(stage_name: str) -> list[str]:
    """Jeux absents de l'apprentissage mais disponibles pendant la période cible : leur première
    interaction, toutes périodes confondues, a lieu avant la fin de la période cible."""
    fit, target = stage(stage_name)
    every = pd.concat([split("train"), split("valid"), split("test")], ignore_index=True)
    first = every.groupby("item_id")["timestamp"].min()
    available = first[first <= target["timestamp"].max()].index
    return sorted(set(available) - set(fit["item_id"]))


def targets(inter: Interactions, target: pd.DataFrame) -> Targets:
    """Utilisateurs connus avec au moins un article cible connu et pas encore vu. Les autres cas
    (utilisateur nouveau, article nouveau, article déjà vu) sont comptés, pas évalués ici."""
    t = target.drop_duplicates(["user_id", "item_id"])
    u = inter.users.get_indexer(t["user_id"])
    i = inter.items.get_indexer(t["item_id"])
    known_u, known_i = u >= 0, i >= 0
    seen = np.zeros(len(t), dtype=bool)
    both = known_u & known_i
    seen[both] = np.asarray(inter.X[u[both], i[both]]).ravel() > 0
    keep = both & ~seen
    df = pd.DataFrame({"u": u[keep], "i": i[keep]})
    grouped = df.groupby("u")["i"].apply(np.asarray)
    stats = {"lignes_cibles": int(len(t)), "utilisateur_nouveau": int((~known_u).sum()),
             "article_nouveau_utilisateur_connu": int((known_u & ~known_i).sum()), "deja_vu": int(seen.sum()),
             "lignes_evaluees": int(keep.sum()), "utilisateurs_evalues": int(len(grouped))}
    return Targets(grouped.index.to_numpy(), list(grouped.to_numpy()), stats)
