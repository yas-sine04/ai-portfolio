"""Rapport d'évaluation : métriques par système (IC bootstrap), comparaison appariée, validation du
juge contre les annotations, figure.

Usage : python -m rageval.report
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from advrag.metrics import bootstrap_ci, paired_bootstrap_diff

from .config import ANNOTATIONS_PATH, ANSWERS_PATH, FIGURES_DIR, JUDGMENTS_PATH, REPORTS_DIR
from .generate import load_jsonl
from .metrics import cohen_kappa, confusion, context_precision, context_recall

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
LABELS = ["correct", "partiel", "incorrect"]


def build_table() -> pd.DataFrame:
    answers = {(r["system"], r["qid"]): r for r in load_jsonl(ANSWERS_PATH)}
    rows = []
    for j in load_jsonl(JUDGMENTS_PATH):
        a = answers[(j["system"], j["qid"])]
        rows.append({"system": j["system"], "qid": j["qid"], "verdict": j["verdict"],
                     "correct": float(j["verdict"] == "correct"),
                     "refused": float(j["verdict"] == "refus"),
                     "relevant": float(j.get("relevance") == "oui"),
                     "faithfulness": j.get("faithfulness"),
                     "fully_faithful": None if j.get("faithfulness") is None else float(j["faithfulness"] == 1.0),
                     "context_precision": context_precision(a["contexts"], a["gold"]),
                     "context_recall": context_recall(a["contexts"], a["gold"]),
                     "latency_s": a["timings"]["total_s"]})
    return pd.DataFrame(rows)


METRICS = {"correct": "Exactitude (réponses correctes)", "faithfulness": "Fidélité (affirmations soutenues)",
           "relevant": "Pertinence (traite la question)", "context_precision": "Précision du contexte",
           "context_recall": "Rappel du contexte", "refused": "Taux de refus"}


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for system, d in df.groupby("system"):
        s = {"n": len(d), "verdicts": d["verdict"].value_counts().to_dict(),
             "latency_p50_s": float(d["latency_s"].median())}
        for m in METRICS:
            v = d[m].dropna().astype(float)
            s[m] = {"mean": round(float(v.mean()), 4), "ci95": [round(x, 3) for x in bootstrap_ci(v)], "n": len(v)}
        out[system] = s
    return out


def compare(df: pd.DataFrame, a: str, b: str) -> dict:
    """Différences appariées (a - b) question par question."""
    pa, pb = df[df.system == a].set_index("qid"), df[df.system == b].set_index("qid")
    common = pa.index.intersection(pb.index)
    out = {}
    for m in ["correct", "relevant", "context_precision", "context_recall", "refused"]:
        d, lo, hi, p = paired_bootstrap_diff(pa.loc[common, m], pb.loc[common, m])
        out[m] = {"diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_value": round(p, 4)}
    both = [q for q in common if pd.notna(pa.loc[q, "faithfulness"]) and pd.notna(pb.loc[q, "faithfulness"])]
    if both:
        d, lo, hi, p = paired_bootstrap_diff(pa.loc[both, "faithfulness"], pb.loc[both, "faithfulness"])
        out["faithfulness"] = {"diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_value": round(p, 4),
                               "n": len(both)}
    return out


def validate_judge() -> dict | None:
    ann = load_jsonl(ANNOTATIONS_PATH)
    if not ann:
        return None
    judg = {(j["system"], j["qid"]): j for j in load_jsonl(JUDGMENTS_PATH)}
    pairs = [(a, judg[(a["system"], a["qid"])]) for a in ann if (a["system"], a["qid"]) in judg
             and judg[(a["system"], a["qid"])]["verdict"] in LABELS]
    human = [a["verdict"] for a, _ in pairs]
    judge = [j["verdict"] for _, j in pairs]
    fh = [a["faithful"] for a, j in pairs if j.get("faithfulness") is not None]
    fj = [j["faithfulness"] == 1.0 for a, j in pairs if j.get("faithfulness") is not None]
    bin_h = ["correct" if v == "correct" else "non" for v in human]
    bin_j = ["correct" if v == "correct" else "non" for v in judge]
    return {"n": len(pairs), "annotators": sorted({a["annotator"] for a in ann}),
            "correctness_accuracy": round(float(np.mean([h == j for h, j in zip(human, judge)])), 4),
            "correctness_kappa": round(cohen_kappa(human, judge), 4),
            "correct_vs_rest_accuracy": round(float(np.mean([h == j for h, j in zip(bin_h, bin_j)])), 4),
            "correct_vs_rest_kappa": round(cohen_kappa(bin_h, bin_j), 4),
            "faithful_n": len(fh),
            "faithful_accuracy": round(float(np.mean([h == j for h, j in zip(fh, fj)])), 4) if fh else None,
            "faithful_kappa": round(cohen_kappa([str(x) for x in fh], [str(x) for x in fj]), 4) if fh else None,
            "human_faithful_rate": round(float(np.mean(fh)), 4) if fh else None,
            "judge_faithful_rate": round(float(np.mean(fj)), 4) if fj else None,
            "confusion_human_rows_judge_cols": confusion(human, judge, LABELS).tolist()}


def plot(summary: dict, validation: dict | None) -> None:
    systems = list(summary)
    keys = ["correct", "faithfulness", "context_precision", "context_recall"]  # pertinence : redondante
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    x = np.arange(len(keys))
    colors = ["#94a3b8", "#2563eb"]
    for i, s in enumerate(systems):
        means = [summary[s][k]["mean"] for k in keys]
        ci = np.array([summary[s][k]["ci95"] for k in keys])
        ax.bar(x + (i - 0.5) * 0.38, means, 0.38, color=colors[i % 2], label=f"{s} (n={summary[s]['n']})",
               yerr=[np.array(means) - ci[:, 0], ci[:, 1] - np.array(means)], capsize=3,
               error_kw={"elinewidth": 0.8})
        for xi, m in zip(x, means):
            ax.text(xi + (i - 0.5) * 0.38, 0.02, f"{m:.2f}", ha="center", fontsize=8,
                    color="white" if i == 1 else "black")
    ax.set_xticks(x, [METRICS[k].replace(" (", "\n(") for k in keys], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Qualité des deux systèmes (LLM juge + métriques de contexte, IC 95 %)")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    if validation:
        m = np.array(validation["confusion_human_rows_judge_cols"])
        ax.imshow(m, cmap="Blues")
        for (r, c), v in np.ndenumerate(m):
            ax.text(c, r, str(v), ha="center", va="center", color="white" if v > m.max() / 2 else "black")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("verdict du LLM juge")
        ax.set_ylabel("annotation de référence")
        ax.set_title(f"Juge vs annotations (n={validation['n']})\nκ = {validation['correctness_kappa']:.2f}, "
                     f"accord {validation['correctness_accuracy']:.0%}")
        ax.spines[["top", "right"]].set_visible(True)
    else:
        ax.axis("off")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "evaluation.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def relevance_redundancy() -> dict:
    """Le juge donne-t-il une pertinence distincte du verdict d'exactitude ? (hors refus)"""
    mapping = {"correct": "oui", "partiel": "partiellement", "incorrect": "non"}
    judged = [j for j in load_jsonl(JUDGMENTS_PATH) if j["verdict"] in mapping]
    same = sum(mapping[j["verdict"]] == j.get("relevance") for j in judged)
    return {"n": len(judged), "relevance_equals_verdict": same, "rate": round(same / len(judged), 4)}


def main() -> dict:
    df = build_table()
    summary = summarize(df)
    systems = list(summary)
    report = {"summary": summary, "validation": validate_judge(), "relevance_redundancy": relevance_redundancy()}
    if len(systems) == 2:
        report["paired_" + f"{systems[1]} - {systems[0]}"] = compare(df, systems[1], systems[0])
    df.to_csv(REPORTS_DIR / "per_question.csv", index=False)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    plot(summary, report["validation"])
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
