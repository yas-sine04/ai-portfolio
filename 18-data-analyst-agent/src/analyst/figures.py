"""Figures du README à partir des rapports BIRD (python -m analyst.figures)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import FIGURES_DIR, REPORTS_DIR  # noqa: E402

NAMES = {"officiel": "Prompt officiel BIRD\n(1 appel)", "agent": "Agent\n(valeurs + correction)",
         "agent_sans_valeurs": "Agent sans\nvaleurs", "agent_sans_correction": "Agent sans\ncorrection",
         "agent_v2": "Agent, consignes\nv2 (écartées)"}
COLORS = {"officiel": "#8d99a6", "agent": "#2a6f97", "agent_sans_valeurs": "#7fa7c4", "agent_sans_correction": "#7fa7c4",
          "agent_v2": "#7fa7c4"}
ISSUES = [("juste", "Juste", "#2a6f97"), ("faux", "Résultat faux", "#c9d1d9"), ("vide", "Résultat vide", "#e0c48c"),
          ("erreur SQL", "Erreur SQL", "#d17a22"), ("refus validation", "Refusée par la validation", "#a23e48"),
          ("délai", "Délai dépassé", "#555555")]


def ex_bars(rep: dict, path) -> None:
    systems = [s for s in NAMES if s in rep["systems"]]
    fig, ax = plt.subplots(figsize=(1.7 * len(systems) + 2.5, 3.8))
    for i, s in enumerate(systems):
        r = rep["systems"][s]
        lo, hi = r["ci95"]
        ax.bar(i, 100 * r["ex"], 0.6, color=COLORS[s])
        ax.errorbar(i, 100 * r["ex"], yerr=[[100 * (r["ex"] - lo)], [100 * (hi - r["ex"])]], color="#333", capsize=4)
        ax.text(i, 100 * hi + 1.5, f"{100 * r['ex']:.1f} %\n({r['correct']}/{rep['n']})", ha="center", fontsize=9)
    ax.set_xticks(range(len(systems)), [NAMES[s] for s in systems], fontsize=9)
    ax.set_ylabel("Exactitude d'exécution (%)")
    ax.set_ylim(0, max(100 * rep["systems"][s]["ci95"][1] for s in systems) + 15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"BIRD Mini-Dev SQLite, {rep['split'].replace('_eval', '')} (n = {rep['n']}), IC 95 % de Wilson", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def issues(rep: dict, path) -> None:
    systems = [s for s in NAMES if s in rep["systems"]]
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(systems) + 1.6))
    for i, s in enumerate(systems):
        left = 0.0
        for key, label, color in ISSUES:
            v = 100 * rep["systems"][s]["issues"].get(key, 0) / rep["n"]
            ax.barh(i, v, left=left, color=color, label=label if i == 0 else None)
            if v >= 4:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if key in ("juste", "erreur SQL", "refus validation", "délai") else "#333")
            left += v
    ax.set_yticks(range(len(systems)), [NAMES[s].replace("\n", " ") for s in systems], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% des questions")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Issue de chaque question", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test_eval"):
        p = REPORTS_DIR / f"bird_{split}.json"
        if p.exists():
            rep = json.loads(p.read_text())
            name = split.replace("_eval", "")
            ex_bars(rep, FIGURES_DIR / f"exactitude_{name}.png")
            issues(rep, FIGURES_DIR / f"issues_{name}.png")


if __name__ == "__main__":
    main()
