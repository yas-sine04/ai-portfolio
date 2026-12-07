"""Figure de synthèse : RAG vs même LLM sans documents, à partir des relectures manuelles.

Usage : python -m rag.compare  (après demo_eval et baseline_no_rag, relectures dans reports/)
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import FIGURES_DIR, REPORTS_DIR
from .pipeline import is_refusal

VERDICTS = [("correct", "Correcte", "#16a34a"), ("partiel", "Partielle", "#facc15"),
            ("refus", "Refus (pas de réponse)", "#94a3b8"), ("incorrect", "Fausse", "#dc2626")]


def counts(review: dict) -> dict[str, int]:
    verdicts = [v["verdict"] for k, v in review.items() if not k.startswith("_")]
    return {v: verdicts.count(v) for v, _, _ in VERDICTS}


def main() -> dict:
    rag = counts(json.loads((REPORTS_DIR / "manual_review.json").read_text()))
    base = counts(json.loads((REPORTS_DIR / "baseline_review.json").read_text()))
    rag_rows = json.loads((REPORTS_DIR / "demo_answers.json").read_text())
    base_rows = json.loads((REPORTS_DIR / "baseline_no_rag.json").read_text())
    refus = {"rag": sum(is_refusal(r["answer"]) for r in rag_rows if not r["in_scope"]),
             "sans_rag": sum(is_refusal(r["answer"]) for r in base_rows if not r["in_scope"]),
             "n": sum(not r["in_scope"] for r in rag_rows)}
    summary = {"rag": rag, "sans_rag": base, "refus_hors_perimetre": refus}

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [3, 1.3]})
    labels = ["Même LLM\nsans documents", "RAG\n(avec sources)"]
    for i, c in enumerate([base, rag]):
        left = 0
        for key, name, color in VERDICTS:
            n = c[key]
            ax.barh(i, n, left=left, color=color, label=name if i == 0 else None, height=0.6)
            if n:
                ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=10,
                        color="white" if key in ("correct", "incorrect") else "black")
            left += n
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel(f"questions de droit du travail (n = {sum(rag.values())})")
    ax.set_title("Exactitude des réponses (relecture manuelle)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax2.bar(labels, [refus["sans_rag"], refus["rag"]], color=["#dc2626", "#16a34a"], width=0.6)
    for x, n in enumerate([refus["sans_rag"], refus["rag"]]):
        ax2.text(x, n + 0.08, str(n), ha="center", va="bottom", fontsize=11)
    ax2.set_ylim(0, refus["n"] + 0.6)
    ax2.set_yticks(range(refus["n"] + 1))
    ax2.set_title(f"Refus hors périmètre (sur {refus['n']})")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "rag_vs_llm.png", dpi=130, bbox_inches="tight")
    (REPORTS_DIR / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
