"""Petit marché synthétique : deux communautés de joueurs, chacune achète surtout ses propres jeux."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def simulate(n_users: int = 400, n_items: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, t0 = [], 1_600_000_000_000
    for u in range(n_users):
        group = u % 2
        pool = np.arange(group * n_items // 2, (group + 1) * n_items // 2)
        items = rng.choice(pool, size=rng.integers(5, 12), replace=False)
        times = np.sort(rng.integers(0, 365 * 86_400_000, len(items)))       # achats étalés sur un an
        for it, t in zip(items, times, strict=True):
            rows.append((f"U{u}", f"I{it}", 5.0, t0 + int(t)))
    return pd.DataFrame(rows, columns=["user_id", "parent_asin", "rating", "timestamp"])


@pytest.fixture()
def market(tmp_path, monkeypatch):
    from recsys import config, data
    df = simulate().sort_values("timestamp")
    cut1, cut2 = df["timestamp"].quantile([0.7, 0.85])
    raw = tmp_path / "raw"
    raw.mkdir()
    parts = [("train", df[df.timestamp < cut1]), ("valid", df[(df.timestamp >= cut1) & (df.timestamp < cut2)]),
             ("test", df[df.timestamp >= cut2])]
    for name, part in parts:
        part.to_csv(raw / f"Video_Games.{name}.csv", index=False)
    monkeypatch.setattr(config, "RAW", raw)
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    (tmp_path / "reports").mkdir()
    data.split.cache_clear()
    yield tmp_path
