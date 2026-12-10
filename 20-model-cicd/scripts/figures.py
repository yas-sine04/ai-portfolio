"""Figures du README, à partir de reports/scenarios.json (porte v2).

    python scripts/figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
FIG = PROJECT / "reports" / "figures"
OK, KO, INK, MUTED, GRID = "#257de0", "#c0392b", "#222222", "#666666", "#e5e5e5"
NAMES = {"reentrainement-mensuel": "Réentraînement mensuel (fév.-mars)",
         "faute-fuseau-horaire": "Faute : fuseau horaire",
         "faute-sans-geometrie": "Faute : sans géométrie", "faute-peu-arbres": "Faute : 60 arbres au lieu de 1 095",
         "faute-zones-decalees": "Faute : zones décalées"}
FAMILIES = {"performance": "performance", "tranches": "arrondissements", "comportement": "comportement",
            "bornes": "bornes", "schéma": "schéma", "latence": "latence"}
XMAX = 0.20
PMIN = 0.90


def _name(c: dict) -> str:
    if c["cas"] in NAMES:
        return NAMES[c["cas"]]
    tag = " (nouvelle)" if c["echantillon"].startswith("nouveau") else ""
    return f"Graine {c['cas'].split('-')[1]}{tag}"


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9, colors=INK)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _ordered(results: dict) -> list[dict]:
    """Sains de l'échantillon initial, puis nouvelles graines, puis fautes."""
    cands = results["candidats"]
    new = [c for c in cands if c["echantillon"].startswith("nouveau")]
    return ([c for c in cands if c["faute"] == "aucune" and c not in new] + new
            + [c for c in cands if c["faute"] != "aucune"])


def candidates(results: dict) -> None:
    """Écart de MAE au champion (IC 95 % par bootstrap de jours) et verdict de la porte v2, pour chaque candidat."""
    cands = _ordered(results)
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(cands) + 1.6))
    for i, c in enumerate(cands):
        y = len(cands) - 1 - i
        cmp_ = c["comparaison_champion"]
        d, lo, hi = cmp_["delta_mae"], cmp_["ic_bas"], cmp_["ic_haut"]
        accepted = c["obtenu"] == "accepté"
        color = OK if accepted else KO
        if d <= XMAX:
            ax.plot([lo, min(hi, XMAX)], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.scatter(d, y, s=46, color=color, marker="o" if accepted else "X", zorder=3,
                       edgecolors="white", linewidths=1)
        else:
            ax.annotate("", xy=(XMAX + 0.012, y), xytext=(XMAX - 0.03, y),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})
            ax.text(XMAX - 0.034, y, f"{d:+.2f} min".replace(".", ","), ha="right", va="center", fontsize=8,
                    color=INK)
        note = ""
        if not accepted:
            note = "échecs : " + ", ".join(sorted({FAMILIES[ch["famille"]] for ch in c["controles"] if not ch["ok"]}))
        if c["attendu"] != c["obtenu"]:
            note = "VERDICT INATTENDU" + (" · " + note if note else "")
        ax.text(XMAX + 0.02, y, note, va="center", fontsize=7.5, color=MUTED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(0.05, color=MUTED, lw=1, ls="--")
    ax.text(0.053, len(cands) - 0.55, "marge de non-infériorité\n(+0,05 min)", fontsize=7.5, color=MUTED, va="bottom")
    ax.set_yticks(range(len(cands)), [_name(c) for c in reversed(cands)])
    ax.set_xlim(-0.10, XMAX + 0.015)
    ax.set_ylim(-0.7, len(cands) + 0.4)
    ax.set_xlabel("MAE du candidat − MAE du champion (min), avril 2024, IC 95 % par bootstrap des jours",
                  fontsize=8.5, color=MUTED)
    _style(ax)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.2f}".replace(".", ",").replace("+0,00", "0")))
    ax.legend(handles=[Line2D([], [], color=OK, marker="o", lw=2, label="accepté par la porte"),
                       Line2D([], [], color=KO, marker="X", lw=2, label="refusé par la porte")],
              loc="upper center", bbox_to_anchor=(0.5, -0.65 / (fig.get_figheight() - 1.2)), ncol=2,
              fontsize=8, frameon=False)
    ax.set_title("Verdict de la porte v2 pour chaque candidat, face au champion (janvier-février, graine 0)",
                 fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "porte_candidats.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def passengers(results: dict) -> None:
    """Contrôle « 1 ou 2 passagers » : seuil absolu de la v1 contre seuil relatif au champion de la v2."""
    cands = [c for c in _ordered(results) if c["comportement"]]
    champ = cands[0]["comportement"]["champion"]["passagers"]
    tol = 0.02
    fig, ax = plt.subplots(figsize=(8.2, 0.33 * len(cands) + 1.7))
    for i, c in enumerate(cands):
        y = len(cands) - 1 - i
        v = c["comportement"]["candidat"]["passagers"]
        if v < PMIN:                         # hors cadre : flèche vers la gauche et valeur écrite
            ax.annotate("", xy=(PMIN - 0.002, y), xytext=(PMIN + 0.006, y),
                        arrowprops={"arrowstyle": "-|>", "color": KO, "lw": 2})
            ax.text(PMIN + 0.007, y, f"{v:.3f}".replace(".", ","), va="center", fontsize=8, color=INK)
            continue
        ax.scatter(v, y, s=46, color=OK if c["obtenu"] == "accepté" else KO,
                   marker="o" if c["obtenu"] == "accepté" else "X", zorder=3, edgecolors="white", linewidths=1)
    ax.axvline(0.99, color=KO, lw=1.2, ls="--")
    ax.text(0.9905, len(cands) - 0.3, "seuil v1 : 0,99\n(absolu)", fontsize=7.5, color=INK, va="bottom")
    ax.axvline(champ, color=INK, lw=1)
    ax.axvline(champ - tol, color=OK, lw=1.2, ls="--")
    label_v2 = f"seuil v2 : champion − 0,02\n= {champ - tol:.3f}".replace(".", ",")
    ax.text(champ - tol - 0.0005, len(cands) - 0.3, label_v2, fontsize=7.5, color=INK, va="bottom", ha="right")
    ax.text(champ + 0.0005, -0.65, f"champion : {champ:.3f}".replace(".", ","), fontsize=7.5, color=INK)
    ax.set_yticks(range(len(cands)), [_name(c) for c in reversed(cands)])
    ax.set_ylim(-0.9, len(cands) + 0.9)
    ax.set_xlim(PMIN - 0.004, 1.004)
    ax.set_xlabel("Part des 300 trajets où passer de 1 à 2 passagers change la durée de moins d'1 min",
                  fontsize=8.5, color=MUTED)
    _style(ax)
    healthy = [c["comportement"]["candidat"]["passagers"] for c in cands if c["faute"] == "aucune"]
    below = sum(v < 0.99 for v in healthy)
    ax.set_title(f"Contrôle « passagers » : {below} candidats sains sur {len(healthy)} et le champion sont sous le "
                 "seuil v1",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(handles=[Line2D([], [], color=OK, marker="o", lw=0, label="accepté (porte v2)"),
                       Line2D([], [], color=KO, marker="X", lw=0, label="refusé (porte v2)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.65 / (fig.get_figheight() - 1.2)), ncol=2,
              fontsize=8, frameon=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    fig.tight_layout()
    fig.savefig(FIG / "porte_v1_v2_passagers.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads((PROJECT / "reports" / "scenarios.json").read_text())
    candidates(res)
    passengers(res)
