"""Figures du README, construites depuis reports/ (rejeu, analyse, politiques)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
RED, INK, MUTED, GRID, SHADE = "#c0392b", "#222222", "#666666", "#e5e5e5", "#f2f2f2"
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
MONTHS_FR = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(COMMA)


def _months(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{MONTHS_FR[mdates.num2date(v).month - 1]} "
                                                            f"{mdates.num2date(v).year}"))


def _weekly() -> tuple[pd.DataFrame, dict]:
    w = pd.read_csv(config.REPORTS / "hebdo.csv", parse_dates=["semaine"])
    w["milieu"] = w["semaine"] + pd.Timedelta(days=3.5)
    return w, json.loads((config.REPORTS / "reference.json").read_text())


def suivi() -> None:
    """MAE hebdomadaire et alertes de dérive des entrées, sur le même axe du temps (deux panneaux)."""
    w, ref = _weekly()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ctrl = w[w["phase"] == "controle"]
    for ax in (a1, a2):
        ax.axvspan(ctrl["semaine"].min(), ctrl["semaine"].max() + pd.Timedelta(days=7), color=SHADE, zorder=0)
        ax.axvline(config.CONGESTION_PRICING, color=MUTED, lw=1, ls=":")
    alert = w["alerte_performance"].astype(bool)
    a1.plot(w["milieu"], w["mae"], color=BLUE, lw=1.8, zorder=2)
    a1.scatter(w.loc[alert, "milieu"], w.loc[alert, "mae"], s=22, color=RED, zorder=3, label="semaine en alerte de "
               "performance", edgecolors="white", linewidths=0.6)
    a1.axhline(ref["seuil_alerte_performance"], color=RED, lw=1, ls="--")
    a1.axhline(ref["mae"], color=MUTED, lw=1)
    quiet = pd.Timestamp("2025-01-08")
    a1.text(quiet, ref["seuil_alerte_performance"] + 0.04, "seuil : 110 % de la réf.", fontsize=7.5,
            color=INK)
    a1.text(quiet, ref["mae"] + 0.04, f"référence : {ref['mae']:.2f} min".replace(".", ","),
            fontsize=7.5, color=INK)
    a1.text(ctrl["semaine"].min() + pd.Timedelta(days=1), 2.95, "contrôle", fontsize=7.5, color=MUTED)
    a1.text(config.CONGESTION_PRICING + pd.Timedelta(days=4), 5.55, "péage urbain\n(5 janv. 2025)", fontsize=7.5,
            color=MUTED, va="top")
    a1.set_ylabel("MAE hebdomadaire (min)", fontsize=8.5, color=MUTED)
    a1.set_ylim(2.9, max(5.6, w["mae"].max() + 0.1))
    a1.legend(loc="upper left", fontsize=8, frameon=False)
    a1.set_title("Champion de janvier-février 2024, jamais réentraîné : erreur et dérive, semaine par semaine",
                 fontsize=10.5, color=INK, loc="left")
    a2.bar(w["milieu"], w["part_colonnes_derive"], width=5, color=np.where(w["alerte_derive"], ORANGE, "#c9c9c9"))
    a2.axhline(config.ALERTS["drift_share"], color=ORANGE, lw=1, ls="--")
    a2.text(w["milieu"].iloc[0], config.ALERTS["drift_share"] + 0.03, "alerte de dérive : ≥ 50 % des colonnes",
            fontsize=7.5, color=INK)
    a2.set_ylabel("Part des 6 colonnes\nd'entrée en dérive", fontsize=8.5, color=MUTED)
    a2.set_ylim(0, 1)
    for ax in (a1, a2):
        _style(ax)
    _months(a2)
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "suivi_hebdo.png", dpi=160)
    plt.close(fig)


def derive_contre_mae() -> None:
    """Chaque semaine du rejeu : score de dérive contre rapport MAE / référence (deux panneaux, même axe y)."""
    w, ref = _weekly()
    a = json.loads((config.REPORTS / "analyse.json").read_text())["correlations"]
    rep = w[w["phase"] == "rejeu"]
    ratio = rep["mae"] / ref["mae"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    specs = [("part_colonnes_derive", "Part des colonnes d'entrée en dérive", "part des 6 colonnes (0 à 1)"),
             ("derive_prediction", "Dérive des prédictions", "Wasserstein normée"),
             ("derive_duree", "Dérive des durées réelles\n(demande les vraies durées)", "Wasserstein normée")]
    for ax, (col, title, xlabel) in zip(axes, specs, strict=True):
        alert = rep["alerte_performance"].astype(bool)
        ax.scatter(rep.loc[~alert, col], ratio[~alert], s=16, color="#9aa5b1", label="sans alerte de performance")
        ax.scatter(rep.loc[alert, col], ratio[alert], s=16, color=RED, label="en alerte de performance")
        ax.axhline(config.ALERTS["performance_ratio"], color=RED, lw=1, ls="--")
        c = a[col]
        ax.set_title(f"{title}\nρ de Spearman = {c['spearman']:+.2f} [{c['ic_bas']:+.2f} ; {c['ic_haut']:+.2f}]"
                     .replace(".", ","), fontsize=8.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(COMMA)
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
        _style(ax)
    axes[0].set_ylabel("MAE de la semaine / MAE de référence", fontsize=8.5, color=MUTED)
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=False)
    fig.suptitle(f"{len(rep)} semaines de rejeu : score de dérive de la semaine contre erreur relative du modèle",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "derive_contre_mae.png", dpi=160)
    plt.close(fig)


def peage() -> None:
    """Biais hebdomadaire des courses internes à la zone de péage moins celui des autres, 2024 contre 2025."""
    d = pd.read_csv(config.REPORTS / "jours.csv", parse_dates=["jour"])
    did = json.loads((config.REPORTS / "analyse.json").read_text())["peage_urbain"]
    d["debut"] = pd.to_datetime(d["semaine"])
    d = d[(d["debut"].dt.month >= 3) & (d["debut"].dt.isocalendar().week >= 9)]   # semaines entières, mars-déc.
    d["annee"] = d["debut"].dt.year
    d["sem"] = d["debut"].dt.isocalendar().week.astype(int)
    g = d.groupby(["annee", "sem"]).sum(numeric_only=True)
    gap = g["somme_err_peage"] / g["courses_peage"] - (g["somme_err"] - g["somme_err_peage"]) / (
        g["courses"] - g["courses_peage"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for year, color in [(2024, "#9aa5b1"), (2025, BLUE)]:
        s = gap.loc[year]
        ax.plot(s.index, s.values, color=color, lw=1.8)
        ax.text(s.index[-1] + 0.4, s.values[-1], str(year), color=INK, fontsize=8, va="center")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Semaine ISO de l'année (semaines commençant de mars à décembre)", fontsize=8.5, color=MUTED)
    ax.set_ylabel("Biais des courses internes au péage\nmoins biais des autres (min)", fontsize=8.5, color=MUTED)
    eff = f"{did['difference_de_differences']:+.2f} min [{did['ic_bas']:+.2f} ; {did['ic_haut']:+.2f}]"
    eff = eff.replace(".", ",")
    ax.set_title(f"Péage urbain de Manhattan : différence de différences du biais = {eff}", fontsize=10.5,
                 color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "peage_urbain.png", dpi=160)
    plt.close(fig)


def politiques() -> None:
    """Écart hebdomadaire de chaque politique avec le champion jamais réentraîné (petits multiples)."""
    path = config.REPORTS / "politiques_hebdo.csv"
    if not path.exists():
        return
    p = pd.read_csv(path, parse_dates=["semaine"])
    summary = json.loads((config.REPORTS / "politiques.json").read_text())
    wide = p.pivot(index="semaine", columns="politique", values="mae")
    panels = [("mensuelle", "Mensuelle", BLUE), ("alerte-performance", "Sur alerte de performance", VIOLET),
              ("alerte-derive", "Sur alerte de dérive des entrées", ORANGE)]
    lim = max((wide[k] - wide["jamais"]).abs().max() for k, _, _ in panels) * 1.15
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True)
    for ax, (key, title, color) in zip(axes, panels, strict=True):
        delta = wide[key] - wide["jamais"]
        ax.bar(delta.index + pd.Timedelta(days=3.5), delta, width=5.5, color=color, linewidth=0)
        ax.axhline(0, color="#999999", lw=0.8)
        for r in summary[key]["detail"]:
            ax.plot(pd.Timestamp(r["semaine"]) + pd.Timedelta(days=3.5), lim * 0.93, marker="v", ms=4.5, color=INK,
                    lw=0)
        info, c = summary[key], summary[key]["contre_jamais"]
        fmt = lambda v: f"{v:+.2f}".replace(".", ",").replace("-", "−")  # noqa: E731
        n = info["reentrainements"]
        ax.set_title(f"{title} : {n} réentraînement{'s' if n > 1 else ''} (▼), écart moyen {fmt(c['delta_mae'])} min "
                     f"[{fmt(c['ic_bas'])} ; {fmt(c['ic_haut'])}]", fontsize=9, color=INK, loc="left")
        ax.set_ylim(-lim, lim)
        _style(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+g}".replace(".", ",").replace("-", "−")
                                                   if v else "0"))
    axes[1].set_ylabel("MAE de la politique − MAE sans réentraînement (min)", fontsize=8.5, color=MUTED)
    _months(axes[-1])
    mae0 = f"{summary['jamais']['mae']:.2f}".replace(".", ",")
    fig.suptitle(f"Écart de MAE hebdomadaire avec le champion jamais réentraîné ({mae0} min sur les 91 semaines)\n"
                 "Au-dessus de 0, la politique fait moins bien. Intervalles à 95 % par bootstrap de jours.",
                 fontsize=10, color=INK, x=0.01, ha="left", linespacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(config.REPORTS / "figures" / "politiques.png", dpi=160)
    plt.close(fig)


def main() -> None:
    (config.REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    suivi()
    derive_contre_mae()
    peage()
    politiques()
