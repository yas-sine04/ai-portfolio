"""Figures du README, construites depuis reports/test.json."""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import config  # noqa: E402

GREY, DARK, BLUE, ORANGE, AQUA = "#8a8f98", "#5b6470", "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#222222", "#666666", "#e5e5e5"
ORDER = ["popularite", "itemknn", "ease", "contenu", "hybride", "tendance"]
# la couleur suit le modèle d'une figure à l'autre ; ItemKNN et l'hybride seul n'apparaissent que sur la figure
# à lignes étiquetées, en gris foncé (bleu, orange et aqua passent le contrôle daltonisme deux à deux)
COLORS = {"popularite": GREY, "itemknn": DARK, "ease": BLUE, "contenu": ORANGE, "hybride": DARK, "tendance": AQUA}
SHORT = {"popularite": "popularité récente", "itemknn": "ItemKNN", "ease": "EASE", "contenu": "contenu",
         "hybride": "hybride", "tendance": "hybride + tendance"}
HISTORY_MODELS = ["popularite", "ease", "contenu", "tendance"]
COMMA = FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ","))


def _fr(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _n(x: int) -> str:
    return f"{x:,}".replace(",", "\u202f")


def _style(ax, grid_axis: str = "x") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def spread(values: list[float], gap: float) -> list[float]:
    """Positions d'étiquettes triées, écartées d'au moins `gap`, chaque groupe centré sur ses valeurs."""
    groups: list[list[float]] = []
    for v in values:
        groups.append([v])
        while len(groups) > 1:
            a, b = groups[-2], groups[-1]
            top_a = sum(a) / len(a) + gap * (len(a) - 1) / 2
            bottom_b = sum(b) / len(b) - gap * (len(b) - 1) / 2
            if bottom_b - top_a >= gap:
                break
            groups[-2:] = [a + b]
    out = []
    for g in groups:
        c = sum(g) / len(g)
        out += [c + gap * (k - (len(g) - 1) / 2) for k in range(len(g))]
    return out


def resultats(t: dict) -> None:
    """NDCG@10 sur test, avec intervalle à 95 %, pour les deux populations de cibles."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    models = [m for m in ORDER if m in t["modeles"]]
    ys = list(range(len(models)))[::-1]
    n_all, n_warm = _n(t["cibles"]["utilisateurs_evalues"]), _n(t["utilisateurs_connus_cibles_connues"])
    titles = {"tous": f"Tous les jeux achetés pendant la période\n(nouveautés comprises ; {n_all} joueurs)",
              "connus": f"Jeux déjà présents à l'apprentissage\n(protocole habituel ; {n_warm} joueurs)"}
    xmax = max(t["modeles"][m][p]["ndcg_ic"][1] for m in models for p in titles) * 1.22
    for ax, (pop, title) in zip(axes, titles.items(), strict=True):
        for y, m in zip(ys, models, strict=True):
            r = t["modeles"][m][pop]
            lo, hi = r["ndcg_ic"]
            ax.plot([lo, hi], [y, y], color=COLORS[m], lw=2, solid_capstyle="round")
            ax.scatter([r["ndcg"]], [y], s=46, color=COLORS[m], edgecolors="white", linewidths=1, zorder=3)
            ax.text(hi + xmax * 0.015, y, _fr(r["ndcg"]), va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(COMMA)
        ax.set_xlabel("NDCG@10", fontsize=8, color=MUTED)
        _style(ax)
    labels = [re.sub(r"(\d)\.(\d)", r"\1,\2", t["modeles"][m]["configuration"]) for m in models]
    axes[0].set_yticks(ys, labels, fontsize=8.5)
    fig.suptitle("NDCG@10 sur la période test (juil. 2022 → sept. 2023), joueurs déjà connus, intervalle à 95 %",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "resultats_test.png", dpi=150)
    plt.close(fig)


def historique(t: dict) -> None:
    """NDCG@10 (tous les achats) selon la longueur de l'historique du joueur."""
    groups = [g for g in t["par_historique"] if g["utilisateurs"]]
    labels = [(f"{g['achats_min']} à {g['achats_max']}" if g["achats_max"] else f"{g['achats_min']} et plus")
              + f"\n{g['utilisateurs']:,} joueurs".replace(",", " ") for g in groups]
    x = list(range(len(groups)))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    models = [m for m in HISTORY_MODELS if m in t["modeles"]]
    for m in models:
        y = [g["ndcg"][m] for g in groups]
        lo = [g["ndcg_ic"][m][0] for g in groups]
        hi = [g["ndcg_ic"][m][1] for g in groups]
        ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.10, lw=0)
        ax.plot(x, y, color=COLORS[m], lw=2, marker="o", ms=5, mec="white", mew=0.8)
    ax.set_ylim(bottom=0)
    ends = sorted(models, key=lambda m: groups[-1]["ndcg"][m])
    ypos = spread([groups[-1]["ndcg"][m] for m in ends], (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055)
    for m, y in zip(ends, ypos, strict=True):        # étiquettes en bout de ligne, sans chevauchement
        ax.text(x[-1] + 0.12, y, SHORT[m], va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(-0.2, x[-1] + 0.75)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Achats du joueur avant la période test", fontsize=8.5, color=MUTED)
    ax.set_ylabel("NDCG@10 (tous les achats)", fontsize=8.5, color=MUTED)
    _style(ax, "y")
    ax.set_title("NDCG@10 sur la période test selon la longueur de l'historique du joueur (bande : IC à 95 %)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "par_historique.png", dpi=150)
    plt.close(fig)


def main() -> None:
    (config.REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    t = json.loads((config.REPORTS / "test.json").read_text())
    resultats(t)
    historique(t)
