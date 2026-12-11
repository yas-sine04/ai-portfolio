"""Choix de la configuration servie, avant le test, selon le critère fixé dans config.py.

Candidats : chaque variante du modèle affiné à chaque troncature (la base TF-IDF n'est pas candidate).
Éligible : la borne basse de l'IC apparié contre PyTorch FP32 à 256 tokens, sur la validation, est
au-dessus de −NON_INFERIORITY. Choisi : l'éligible dont la latence p95 (une critique, 4 fils) est la plus
basse. La référence est toujours éligible : il y a toujours un choix.
"""
from __future__ import annotations

import json

from . import config
from .evaluate import parse

REFERENCE = "pytorch-fp32"
THREADS, BATCH = 4, 1


def choose(validation: dict, latency: list[dict]) -> dict:
    rows = []
    for c, r in validation["configurations"].items():
        variant, max_len = parse(c)
        if variant not in config.VARIANTS:
            continue
        lat = next((x for x in latency if x["variante"] == variant and x["max_len"] == max_len
                    and x["fils"] == THREADS and x["lot"] == BATCH), None)
        if lat is None:
            raise SystemExit(f"latence manquante pour {c} ({THREADS} fils, lot de {BATCH}) : relancer `bench`")
        low = 0.0 if c == REFERENCE else r["contre_reference"]["ic_bas"]
        rows.append({"configuration": c, "variante": variant, "max_len": max_len, "p95_ms": lat["p95_ms"],
                     "exactitude_validation": r["exactitude"], "ic_bas_contre_reference": low,
                     "eligible": low >= -config.NON_INFERIORITY})
    rows.sort(key=lambda r: r["p95_ms"])
    best = next(r for r in rows if r["eligible"])
    return {"critere": f"p95 minimale ({THREADS} fils, une critique) parmi les configurations dont la borne basse "
                       f"de l'IC apparié contre {REFERENCE} est ≥ −{100 * config.NON_INFERIORITY:g} point",
            "n_validation": validation.get("n"), "choix": best, "candidats": rows}


def run(log=print) -> dict:
    validation = json.loads((config.REPORTS / "validation.json").read_text())
    latency = json.loads((config.REPORTS / "latence.json").read_text())
    out = choose(validation, latency)
    for r in out["candidats"]:
        mark = "<- choisi" if r is out["choix"] else ("" if r["eligible"] else "(non éligible)")
        log(f"{r['configuration']:22s} p95 {r['p95_ms']:7.1f} ms  validation {r['exactitude_validation']:.4f}  "
            f"borne basse {100 * r['ic_bas_contre_reference']:+.2f} pt  {mark}")
    (config.REPORTS / "choix.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out
