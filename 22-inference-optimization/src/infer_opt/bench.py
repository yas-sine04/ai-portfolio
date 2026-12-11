"""Latence de bout en bout (tokenisation + modèle + softmax), mesurée dans un processus neuf par configuration.

Un processus par mesure : la mémoire résidente et le temps de chargement ne sont pas faussés par les
variantes précédentes. Les requêtes sont de vraies critiques de validation, dans un ordre aléatoire fixe.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

from . import config, data


def _load(variant: str, threads: int):
    """Renvoie (fonction texts -> probabilités, tokeniseur ou None)."""
    model_dir = config.WORK / "pytorch-fp32"
    if variant == "tfidf":
        from . import baseline
        m = baseline.load()
        return lambda texts, max_len: baseline.predict_proba(m, texts)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    if variant == "pytorch-fp32":
        import torch
        from transformers import AutoModelForSequenceClassification
        torch.set_num_threads(threads)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

        def f(texts, max_len):
            with torch.inference_mode():
                enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                return torch.softmax(model(**enc).logits, dim=-1)[:, 1].numpy()
        return f
    from . import export
    sess = export.session(export.paths()[variant], threads=threads)

    def g(texts, max_len):
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="np")
        logits = sess.run(["logits"], {k: enc[k].astype(np.int64) for k in export.INPUTS})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e[:, 1] / e.sum(axis=1)
    return g


def measure(variant: str, threads: int, batch: int, max_len: int = config.MAX_LEN,
            calls: int = config.LATENCY_CALLS) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    t = time.perf_counter()
    f = _load(variant, threads)
    load_s = time.perf_counter() - t
    texts = data.dev()["texte"].tolist()
    rng = np.random.default_rng(config.SEED)
    order = rng.permutation(len(texts))
    total = calls + config.WARMUP_CALLS
    requests = [[texts[order[(i * batch + j) % len(texts)]] for j in range(batch)] for i in range(total)]
    for r in requests[:config.WARMUP_CALLS]:
        f(r, max_len)
    lat = np.empty(calls)
    for i, r in enumerate(requests[config.WARMUP_CALLS:]):
        t = time.perf_counter()
        f(r, max_len)
        lat[i] = time.perf_counter() - t
    ms = lat * 1000
    return {"variante": variant, "fils": threads, "lot": batch, "max_len": max_len, "appels": calls,
            "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
            "p99_ms": float(np.percentile(ms, 99)), "moyenne_ms": float(ms.mean()),
            "critiques_par_s": float(batch * calls / lat.sum()), "chargement_s": round(load_s, 2),
            "memoire_max_mo": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def run_isolated(variant: str, threads: int, batch: int, max_len: int = config.MAX_LEN,
                 calls: int | None = None) -> dict:
    """Lance `measure` dans un processus Python neuf et renvoie son résultat."""
    cmd = [sys.executable, "-m", "infer_opt", "bench-un", "--variante", variant, "--fils", str(threads),
           "--lot", str(batch), "--max-len", str(max_len)]
    if calls:
        cmd += ["--appels", str(calls)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                         env={**os.environ, "OMP_NUM_THREADS": str(threads), "TOKENIZERS_PARALLELISM": "false"})
    return json.loads(out.stdout.strip().splitlines()[-1])


def plan(variants: list[str]) -> list[tuple[str, int, int, int]]:
    """(variante, fils, lot, troncature) : la grille complète à 256 tokens, puis la mesure du critère
    (4 fils, une critique) aux autres troncatures."""
    grid = [(v, t, b, config.MAX_LEN) for v in variants for t in config.THREADS for b in config.BATCH_SIZES]
    return grid + [(v, 4, 1, m) for v in variants if v != "tfidf" for m in config.TRUNCATIONS if m != config.MAX_LEN]


def run(variants: list[str], resume: bool = False, log=print) -> list[dict]:
    """Chaque mesure est écrite dès qu'elle est faite ; `resume` saute celles déjà dans latence.json."""
    path = config.REPORTS / "latence.json"
    rows = json.loads(path.read_text()) if resume and path.exists() else []
    done = {(r["variante"], r["fils"], r["lot"], r["max_len"]) for r in rows}
    for v, threads, batch, max_len in plan(variants):
        if (v, threads, batch, max_len) in done:
            continue
        calls = config.LATENCY_CALLS if batch == 1 else max(50, config.LATENCY_CALLS // 10)
        r = run_isolated(v, threads, batch, max_len=max_len, calls=calls)
        rows.append(r)
        path.write_text(json.dumps(rows, indent=1))
        log(f"{v:15s} max_len={max_len} fils={threads} lot={batch:2d} p50 {r['p50_ms']:7.1f} ms  "
            f"p95 {r['p95_ms']:7.1f} ms  {r['critiques_par_s']:7.1f} critiques/s  mémoire {r['memoire_max_mo']:.0f} Mo")
    return rows
