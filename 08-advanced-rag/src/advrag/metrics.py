"""Métriques de récupération, définies par rapport à la position du passage de référence."""
from __future__ import annotations

import numpy as np

from .chunkers import Span


def overlap(span: Span, doc_id: str, start: int, end: int) -> int:
    if span.doc_id != doc_id:
        return 0
    return max(0, min(span.end, end) - max(span.start, start))


def is_relevant(span: Span, q: dict, min_frac: float = 0.5) -> bool:
    """Un passage est pertinent s'il contient au moins la moitié du passage de référence."""
    return overlap(span, q["doc_id"], q["start"], q["end"]) >= min_frac * (q["end"] - q["start"])


def context_recall(spans: list[Span], q: dict) -> float:
    """Part des caractères du passage de référence couverts par l'union des passages récupérés."""
    covered = np.zeros(q["end"] - q["start"], dtype=bool)
    for s in spans:
        if s.doc_id == q["doc_id"]:
            a, b = max(s.start, q["start"]), min(s.end, q["end"])
            if b > a:
                covered[a - q["start"]:b - q["start"]] = True
    return float(covered.mean())


def query_metrics(ranked: list[Span], q: dict, ks=(1, 3, 5, 10)) -> dict:
    rel = [is_relevant(s, q) for s in ranked]
    first = next((i for i, r in enumerate(rel) if r), None)
    out = {"mrr": 0.0 if first is None else 1.0 / (first + 1)}
    for k in ks:
        out[f"hit@{k}"] = float(any(rel[:k]))
        out[f"doc_hit@{k}"] = float(any(s.doc_id == q["doc_id"] for s in ranked[:k]))
    out["context_recall@5"] = context_recall(ranked[:5], q)
    return out


def bootstrap_ci(values, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a, b, n: int = 2000, seed: int = 0) -> tuple[float, float, float, float]:
    """Différence moyenne (a - b) sur les mêmes questions : (diff, IC 95 % bas, IC 95 % haut, p-value
    bilatérale approchée)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(min(1.0, p))
