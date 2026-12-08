"""Évaluation sur les reçus de test : règles vs LLM (prompt + validation) vs LLM (grammaire + validation).

Les prédictions sont mises en cache (data/predictions/<méthode>_<split>.jsonl) : relancer reprend là
où le calcul s'est arrêté.
Usage : python -m extract.evaluate [--split test|dev] [--methods rules,prompt,grammar] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import baseline
from .config import CACHE_DIR, FIELDS, FIGURES_DIR, REPORTS_DIR
from .data import load_samples, split
from .normalize import field_match, similarity

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
METHOD_LABELS = {"rules": "Règles (regex)", "prompt": "LLM : prompt + validation",
                 "grammar": "LLM : grammaire + validation"}


def bootstrap_ci(values, n: int = 2000, seed: int = 0) -> list[float]:
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def paired_diff(a, b, n: int = 2000, seed: int = 0) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    means = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)], "p_value": round(float(min(1.0, p)), 4)}


def predict(method: str, samples, split_name: str) -> list[dict]:
    path = CACHE_DIR / f"{method}_{split_name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = ({json.loads(line)["sid"]: json.loads(line) for line in path.read_text().splitlines()}
              if path.exists() else {})
    llm = None
    for s in samples:
        if s.sid in cached:
            continue
        if method == "rules":
            row = {"sid": s.sid, "pred": baseline.extract(s.text), "valid": True, "attempts": 1, "errors": [],
                   "latency_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
        else:
            from rag.llm import OpenAICompatibleLLM

            from .llm_extract import extract
            llm = llm or OpenAICompatibleLLM()
            row = {"sid": s.sid, **extract(llm, s.text, method).to_dict()}
            print(f"[{method}] {s.sid} valide={row['valid']} tentatives={row['attempts']} "
                  f"{row['latency_s']:.1f}s", flush=True)
        cached[s.sid] = row
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return [cached[s.sid] for s in samples]


def score(samples, preds) -> pd.DataFrame:
    rows = []
    for s, p in zip(samples, preds):
        r = {"sid": s.sid}
        for f in FIELDS:
            if s.gold[f] is None:      # vérité terrain absente (4 dates, 2 totaux) : non évalué
                r[f] = np.nan
            else:
                r[f] = float(field_match(f, p["pred"][f], s.gold[f]))
        r["all_fields"] = float(all(r[f] == 1.0 for f in FIELDS if not np.isnan(r[f])))
        r["company_sim"] = similarity(p["pred"]["company"], s.gold["company"])
        r["address_sim"] = similarity(p["pred"]["address"], s.gold["address"])
        r.update(valid=float(p["valid"]), first_try=float(p["valid"] and p["attempts"] == 1),
                 attempts=p["attempts"], latency_s=p["latency_s"], completion_tokens=p["completion_tokens"])
        rows.append(r)
    return pd.DataFrame(rows)


def main(split_name: str = "test", methods=("rules", "prompt", "grammar"), limit: int | None = None) -> dict:
    samples = split(load_samples())[split_name][:limit]
    tables = {m: score(samples, predict(m, samples, split_name)) for m in methods}
    report = {"split": split_name, "n": len(samples), "methods": {}}
    for m, df in tables.items():
        res = {}
        for col in FIELDS + ["all_fields"]:
            v = df[col].dropna()
            res[col] = {"acc": round(float(v.mean()), 4), "ci95": bootstrap_ci(v), "n": int(len(v))}
        res.update({"company_sim": round(float(df.company_sim.mean()), 4),
                    "address_sim": round(float(df.address_sim.mean()), 4),
                    "valid_rate": round(float(df.valid.mean()), 4), "first_try_valid_rate": round(float(df.first_try.mean()), 4),
                    "mean_attempts": round(float(df.attempts.mean()), 3),
                    "latency_p50_s": round(float(statistics.median(df.latency_s)), 2),
                    "completion_tokens_mean": round(float(df.completion_tokens.mean()), 1)})
        report["methods"][m] = res
        df.to_csv(REPORTS_DIR / f"scores_{m}_{split_name}.csv", index=False)
    pairs = [("grammar", "rules"), ("prompt", "rules"), ("grammar", "prompt")]
    report["paired"] = {f"{a} - {b}": {c: paired_diff(tables[a][c].fillna(0), tables[b][c].fillna(0))
                                       for c in ["all_fields"] + FIELDS}
                        for a, b in pairs if a in tables and b in tables}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"metrics_{split_name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if split_name == "test":
        plot(report)
    print(json.dumps(report["methods"], indent=2, ensure_ascii=False))
    return report


def plot(report: dict) -> None:
    methods = list(report["methods"])
    cols = FIELDS + ["all_fields"]
    names = ["Raison sociale", "Adresse", "Date", "Total", "Les 4 champs\njustes"]
    colors = {"rules": "#94a3b8", "prompt": "#93c5fd", "grammar": "#2563eb"}
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(cols))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        acc = np.array([report["methods"][m][c]["acc"] for c in cols])
        ci = np.array([report["methods"][m][c]["ci95"] for c in cols])
        pos = x + (i - (len(methods) - 1) / 2) * w
        ax.bar(pos, acc, w, color=colors.get(m, "#888"), label=METHOD_LABELS.get(m, m),
               yerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=2, error_kw={"elinewidth": 0.7})
        for px, a, hi in zip(pos, acc, ci[:, 1]):
            ax.text(px, hi + 0.015, f"{a:.0%}", ha="center", fontsize=7)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("exactitude (correspondance exacte)")
    ax.set_title(f"Extraction de reçus SROIE : {report['n']} reçus de test, magasins jamais vus (IC 95 %)")
    ax.legend(fontsize=8, loc="upper center", ncol=len(methods), frameon=False)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "extraction.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--methods", default="rules,prompt,grammar")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    main(a.split, tuple(a.methods.split(",")), a.limit)
