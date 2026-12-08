"""AP de détection calculée par nos soins (même définition que COCO : appariement glouton par confiance
décroissante à IoU ≥ 0,5, précision interpolée sur 101 points de rappel).

Pourquoi la recoder alors qu'Ultralytics la donne ? Pour (1) des intervalles de confiance par bootstrap
sur les images, (2) évaluer un modèle COCO sur la seule classe « personne » avec exactement le même
calcul. Un test vérifie l'accord avec Ultralytics sur le modèle fine-tuné (rapporté dans le README).
"""
from __future__ import annotations

import numpy as np

from .compliance import Box


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def match_image(preds: list[Box], gts: list[Box], cls: int, thr: float = 0.5) -> tuple[list[tuple[float, int]], int]:
    """(confiance, vrai positif) de chaque prédiction de la classe, et nombre de boîtes réelles."""
    P = sorted((p for p in preds if p.cls == cls), key=lambda b: -b.conf)
    G = [g for g in gts if g.cls == cls]
    used = [False] * len(G)
    out = []
    for p in P:
        best, j = thr, -1
        for k, g in enumerate(G):
            if not used[k]:
                o = iou(p, g)
                if o >= best:
                    best, j = o, k
        if j >= 0:
            used[j] = True
        out.append((p.conf, int(j >= 0)))
    return out, len(G)


def ap_from_matches(matches: list[tuple[float, int]], n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if not matches:
        return 0.0
    m = sorted(matches, key=lambda t: -t[0])
    tp = np.cumsum([t for _, t in m])
    fp = np.cumsum([1 - t for _, t in m])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]          # enveloppe décroissante
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, grid, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


class APEvaluator:
    """Appariements calculés une fois par image ; le bootstrap rééchantillonne les images."""

    def __init__(self, preds: list[list[Box]], gts: list[list[Box]], classes: list[int]):
        self.classes = classes
        self.per_image = [{c: match_image(p, g, c) for c in classes} for p, g in zip(preds, gts)]

    def ap(self, idx=None) -> dict[int, float]:
        idx = range(len(self.per_image)) if idx is None else idx
        out = {}
        for c in self.classes:
            matches, n = [], 0
            for i in idx:
                m, k = self.per_image[i][c]
                matches += m
                n += k
            out[c] = ap_from_matches(matches, n)
        return out

    def bootstrap(self, n_boot: int = 1000, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        n = len(self.per_image)
        samples = {c: [] for c in self.classes}
        means = []
        for _ in range(n_boot):
            a = self.ap(rng.integers(0, n, n))
            for c in self.classes:
                samples[c].append(a[c])
            means.append(np.nanmean(list(a.values())))
        ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
        return {"par_classe": {c: ci(samples[c]) for c in self.classes}, "moyenne": ci(means)}


def paired_bootstrap(a: APEvaluator, b: APEvaluator, cls: int | None = None, n_boot: int = 1000,
                     seed: int = 0) -> dict:
    """Différence A − B (AP d'une classe, ou mAP si cls est None) en rééchantillonnant les mêmes images.

    p bilatéral = 2 × min(P(diff ≤ 0), P(diff ≥ 0)) sur les rééchantillonnages.
    """
    def score(ev, idx):
        ap = ev.ap(idx)
        return ap[cls] if cls is not None else float(np.nanmean(list(ap.values())))
    rng = np.random.default_rng(seed)
    n = len(a.per_image)
    assert n == len(b.per_image), "les deux évaluateurs doivent porter sur les mêmes images"
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(score(a, idx) - score(b, idx))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"difference": score(a, None) - score(b, None),
            "ic95": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))],
            "p_bootstrap": float(min(1.0, p))}
