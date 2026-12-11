"""Contrôle du service lancé (image Docker) : mêmes réponses que le calcul hors ligne, latence vue du client.

Le service reçoit une critique par appel ; il est comparé au calcul hors ligne fait de même (une critique à
la fois) et à celui de la validation (lots de 64). En INT8 dynamique, les deux diffèrent : l'échelle des
activations est calculée sur tout le lot.

Les requêtes reprennent le protocole du bench : une critique par requête, des critiques de validation dans
un ordre aléatoire fixe, 30 requêtes de chauffe. Le client garde sa connexion ouverte, comme un vrai appelant.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import config, data, evaluate


def run(url: str = "http://127.0.0.1:8000", calls: int = config.LATENCY_CALLS, log=print) -> dict:
    import httpx
    chosen = json.loads((config.REPORTS / "choix.json").read_text())["choix"]
    texts = data.dev()["texte"].tolist()
    order = np.random.default_rng(config.SEED).permutation(len(texts))
    requests = [int(order[i % len(texts)]) for i in range(config.WARMUP_CALLS + calls)]
    measured = list(dict.fromkeys(requests[config.WARMUP_CALLS:]))
    batched = evaluate.probabilities(chosen["variante"], texts, chosen["max_len"])[measured]   # lots de 64
    one = evaluate.probabilities(chosen["variante"], [texts[i] for i in measured], chosen["max_len"], batch=1)
    client_ms, server_ms, served = [], [], {}
    with httpx.Client(base_url=url, timeout=30) as c:
        health = c.get("/health").raise_for_status().json()
        for k, i in enumerate(requests):
            t = time.perf_counter()
            r = c.post("/predict", json={"textes": [texts[i]]}).raise_for_status().json()
            dt = (time.perf_counter() - t) * 1000
            if k >= config.WARMUP_CALLS:
                client_ms.append(dt)
                server_ms.append(r["duree_ms"])
                served[i] = r["probabilite_positive"][0]
    p = np.array([served[i] for i in measured])
    out = {"sante": health, "appels": calls,
           "client_p50_ms": float(np.percentile(client_ms, 50)), "client_p95_ms": float(np.percentile(client_ms, 95)),
           "serveur_p50_ms": float(np.percentile(server_ms, 50)), "serveur_p95_ms": float(np.percentile(server_ms, 95)),
           "critiques_comparees": len(measured),
           "une_a_une": {"accord_decisions": float(((p >= 0.5) == (one >= 0.5)).mean()),
                         "ecart_max_proba": float(np.abs(p - one).max())},
           "lots_64": {"accord_decisions": float(((p >= 0.5) == (batched >= 0.5)).mean()),
                       "ecart_max_proba": float(np.abs(p - batched).max()),
                       "ecart_moyen_proba": float(np.abs(p - batched).mean())}}
    (config.REPORTS / "service.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1, ensure_ascii=False))
    return out
