"""Critiques Allociné : découpage officiel (entraînement, validation, test), sous-échantillons fixes."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config


@lru_cache(maxsize=3)
def split(name: str) -> pd.DataFrame:
    df = pd.read_parquet(config.RAW / f"{name}.parquet")
    return df.rename(columns={"review": "texte", "label": "etiquette"}).reset_index(drop=True)


def train() -> pd.DataFrame:
    df = split("train")
    n = config.TRAIN_N
    return df.sample(n=n, random_state=config.SEED).reset_index(drop=True) if n and len(df) > n else df


def dev() -> pd.DataFrame:
    """Sous-échantillon de validation : choix de la troncature, calibration, critère de sélection."""
    df = split("validation")
    return df.sample(n=min(config.DEV_N, len(df)), random_state=config.SEED).reset_index(drop=True)


def test() -> pd.DataFrame:
    """Les 20 000 critiques de test, utilisées une seule fois, à la fin."""
    return split("test")
