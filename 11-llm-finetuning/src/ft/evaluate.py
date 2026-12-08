"""Compare, sur les 120 reçus de test du projet 10 (magasins jamais vus) :
  - Qwen2.5-0.5B de base (zéro exemple), - le même avec 2 exemples dans le prompt (few-shot),
  - le même fine-tuné avec LoRA,
et rappelle les résultats du modèle 8 fois plus gros (Qwen3-4B) et des règles, issus du projet 10.
Même prompt, même validation Pydantic avec nouvelles tentatives, même notation.

Usage : python -m ft.evaluate
"""
from __future__ import annotations

import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extract.config import FIELDS
from extract.data import load_samples, split
from extract.errors import analyze
from extract.evaluate import bootstrap_ci, paired_diff, score
from extract.llm_extract import extract

from .config import FIGURES_DIR, J11_PRED_DIR, N_FEWSHOT, PRED_DIR, REPORTS_DIR

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
CONFIGS = {"base": "0,5B de base", "fewshot": f"0,5B + {N_FEWSHOT} exemples", "lora": "0,5B fine-tuné (LoRA)"}
REFERENCES = {"rules": "Règles (projet 10)", "grammar": "Qwen3-4B (projet 10)"}


def predict(config: str, samples, train_samples) -> list[dict]:
    from .infer import HFChatModel, few_shot_examples
    path = PRED_DIR / f"{config}_test.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = {json.loads(x)["sid"]: json.loads(x) for x in path.read_text().splitlines()} if path.exists() else {}
    model = None
    for s in samples:
        if s.sid in cached:
            continue
        if model is None:
            model = HFChatModel(adapter=config == "lora",
                                few_shot=few_shot_examples(train_samples, N_FEWSHOT) if config == "fewshot" else None)
        row = {"sid": s.sid, **extract(model, s.text, "prompt").to_dict()}
        cached[s.sid] = row
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{config}] {s.sid} valide={row['valid']} tentatives={row['attempts']} {row['latency_s']:.1f}s",
              flush=True)
    return [cached[s.sid] for s in samples]


def load_reference(method: str, samples) -> list[dict] | None:
    path = J11_PRED_DIR / f"{method}_test.jsonl"
    if not path.exists():
        return None
    rows = {json.loads(x)["sid"]: json.loads(x) for x in path.read_text().splitlines()}
    return [rows[s.sid] for s in samples] if all(s.sid in rows for s in samples) else None


def summarize(df: pd.DataFrame) -> dict:
    res = {c: {"acc": round(float(df[c].dropna().mean()), 4), "ci95": bootstrap_ci(df[c].dropna())}
           for c in FIELDS + ["all_fields"]}
    res.update(valid_rate=round(float(df.valid.mean()), 4), first_try_valid_rate=round(float(df.first_try.mean()), 4),
               mean_attempts=round(float(df.attempts.mean()), 3),
               latency_p50_s=round(float(statistics.median(df.latency_s)), 2))
    return res


def main() -> dict:
    parts = split(load_samples())
    test = parts["test"]
    preds_by = {c: predict(c, test, parts["train"]) for c in CONFIGS}
    for m in REFERENCES:
        preds = load_reference(m, test)
        if preds:
            preds_by[m] = preds
    tables = {k: score(test, v) for k, v in preds_by.items()}
    report = {"n_test": len(test), "results": {k: summarize(v) for k, v in tables.items()}, "paired": {},
              "errors": {k: analyze(test, {r["sid"]: r["pred"] or {} for r in preds_by[k]}) for k in preds_by}}
    for a, b in [("lora", "base"), ("lora", "fewshot"), ("lora", "grammar"), ("lora", "rules")]:
        if a in tables and b in tables:
            report["paired"][f"{a} - {b}"] = {c: paired_diff(tables[a][c].fillna(0), tables[b][c].fillna(0))
                                              for c in ["all_fields"] + FIELDS}
    train_summary = REPORTS_DIR / "train_summary.json"
    if train_summary.exists():
        report["training"] = json.loads(train_summary.read_text())
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    plot(report)
    print(json.dumps(report["results"], indent=2, ensure_ascii=False))
    return report


def plot(report: dict) -> None:
    order = [k for k in ["rules", "base", "fewshot", "lora", "grammar"] if k in report["results"]]
    labels = {**CONFIGS, **REFERENCES}
    colors = {"rules": "#cbd5e1", "base": "#fca5a5", "fewshot": "#fdba74", "lora": "#2563eb", "grammar": "#64748b"}
    cols, names = FIELDS + ["all_fields"], ["Raison sociale", "Adresse", "Date", "Total", "Les 4 champs\njustes"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    x, w = np.arange(len(cols)), 0.8 / len(order)
    for i, k in enumerate(order):
        acc = np.array([report["results"][k][c]["acc"] for c in cols])
        ci = np.array([report["results"][k][c]["ci95"] for c in cols])
        pos = x + (i - (len(order) - 1) / 2) * w
        ax.bar(pos, acc, w, color=colors[k], label=labels[k], yerr=[acc - ci[:, 0], ci[:, 1] - acc],
               capsize=2, error_kw={"elinewidth": 0.6})
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("exactitude (correspondance exacte)")
    ax.set_title(f"Extraction de reçus : {report['n_test']} reçus de test, magasins jamais vus (IC 95 %)")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax = axes[1]
    log_path = REPORTS_DIR / "train_log.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        tr = log.dropna(subset=["train_loss"])
        ax.plot(tr.step, tr.train_loss, color="#93c5fd", lw=0.8, label="entraînement (par pas)")
        ax.plot(tr.step, tr.train_loss.rolling(8, min_periods=1).mean(), color="#2563eb", lw=2,
                label="entraînement (moyenne glissante, 8 pas)")
        dv = log.dropna(subset=["dev_loss"])
        ax.plot(dv.step, dv.dev_loss, "o-", color="#dc2626", label="validation (reçus de dev)")
        ax.set(xlabel="pas d'optimisation", ylabel="perte (entropie croisée sur le JSON)", title="Courbes d'apprentissage")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "finetuning.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
