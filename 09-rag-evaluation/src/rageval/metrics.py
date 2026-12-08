"""Métriques de contexte (sans LLM) et accord entre le juge et les annotations."""
from __future__ import annotations

import numpy as np


def _overlap(c: dict, gold: dict) -> int:
    if c["doc_id"] != gold["doc_id"]:
        return 0
    return max(0, min(c["end"], gold["end"]) - max(c["start"], gold["start"]))


def context_precision(contexts: list[dict], gold: dict, min_frac: float = 0.5) -> float:
    """Précision moyenne (AP) des extraits classés : récompense un extrait pertinent placé tôt.
    Un extrait est pertinent s'il couvre au moins la moitié du passage de référence."""
    need = min_frac * (gold["end"] - gold["start"])
    rel = [_overlap(c, gold) >= need for c in contexts]
    if not any(rel):
        return 0.0
    hits, precisions = 0, []
    for i, r in enumerate(rel, start=1):
        if r:
            hits += 1
            precisions.append(hits / i)
    return float(np.mean(precisions))


def context_recall(contexts: list[dict], gold: dict) -> float:
    """Part des caractères du passage de référence présents dans l'union des extraits."""
    covered = np.zeros(gold["end"] - gold["start"], dtype=bool)
    for c in contexts:
        if c["doc_id"] == gold["doc_id"]:
            a, b = max(c["start"], gold["start"]), min(c["end"], gold["end"])
            if b > a:
                covered[a - gold["start"]:b - gold["start"]] = True
    return float(covered.mean())


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Accord au-delà du hasard entre deux annotateurs (1 = parfait, 0 = hasard)."""
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def confusion(a: list[str], b: list[str], labels: list[str]) -> np.ndarray:
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for x, y in zip(a, b):
        m[labels.index(x), labels.index(y)] += 1
    return m
