"""Figures du README, construites depuis reports/ (latence.json, validation.json, choix.json, test.json)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

from . import choice as choice_mod  # noqa: E402
from . import config  # noqa: E402
from .evaluate import parse  # noqa: E402

INK, MUTED, GRID = "#222222", "#666666", "#e5e5e5"
# gris pour les deux références (base TF-IDF, modèle non optimisé), couleur pour les variantes ONNX ;
# bleu, orange et aqua passent le contrôle daltonisme sur toutes les paires ; chaque point est étiqueté
COLORS = {"tfidf": "#9aa5b1", "pytorch-fp32": "#5b6470", "onnx-fp32": "#257de0", "onnx-int8-dyn": "#f47230",
          "onnx-int8-stat": "#00b894"}
NAMES = {"tfidf": "TF-IDF + rég. logistique", "pytorch-fp32": "PyTorch FP32", "onnx-fp32": "ONNX Runtime FP32",
         "onnx-int8-dyn": "ONNX Runtime INT8 dynamique", "onnx-int8-stat": "ONNX Runtime INT8 statique"}
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
MARKERS = {128: "v", 256: "o", 512: "^"}


def _lat(lat: list[dict], variant: str, max_len: int, threads: int = 4, batch: int = 1) -> dict | None:
    return next((x for x in lat if x["variante"] == variant and x["max_len"] == max_len and x["fils"] == threads
                 and x["lot"] == batch), None)


def _name(configuration: str) -> str:
    variant, max_len = parse(configuration)
    return NAMES[variant] + ("" if max_len == config.MAX_LEN or variant == "tfidf" else f", {max_len} tokens")


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _log_ms(ax) -> None:
    """Axe des x en ms, échelle log, graduations lisibles (10, 15, 20, 30…) au lieu de 2×10¹."""
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    ticks = [t for t in (1, 2, 5, 10, 15, 20, 30, 40, 60, 100, 150, 200, 300, 500, 1000) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(COMMA)
    ax.xaxis.set_minor_formatter(NullFormatter())


def _int(n: int) -> str:
    return f"{n:,}".replace(",", "\u202f")


def _fr(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def pareto() -> None:
    """Exactitude de test contre latence p95 (une critique par requête, 4 fils)."""
    lat = json.loads((config.REPORTS / "latence.json").read_text())
    test = json.loads((config.REPORTS / "test.json").read_text())
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    confs = test["configurations"]
    # ONNX FP32 rend exactement les décisions de PyTorch : une seule étiquette pour les deux points superposés
    merged = confs.get("onnx-fp32", {}).get("accord_decisions") == 1.0 and "pytorch-fp32" in confs
    for c, r in confs.items():
        variant, max_len = parse(c)
        row = _lat(lat, variant, max_len)
        if row is None:
            continue
        x, y = row["p95_ms"], 100 * r["exactitude"]
        ax.errorbar(x, y, yerr=[[y - 100 * r["ic_bas"]], [100 * r["ic_haut"] - y]], fmt=MARKERS[max_len], ms=8,
                    color=COLORS[variant], ecolor=COLORS[variant], elinewidth=1.2, capsize=3, mec="white", mew=1)
        if merged and c == "pytorch-fp32":
            continue
        place = {"xytext": (8, -4), "ha": "left", "va": "top"}
        text = f"{_name(c)}\n{_fr(y)} %, p95 {_fr(x)} ms"
        if merged and c == "onnx-fp32":
            ref = _lat(lat, "pytorch-fp32", max_len)["p95_ms"]
            text = ("PyTorch FP32 et ONNX Runtime FP32\n(décisions identiques)\n"
                    f"{_fr(y)} %, p95 {_fr(ref)} et {_fr(x)} ms")
            place = {"xytext": (10, 0), "ha": "left", "va": "center"}
        if c == test["choix"]:
            text = f"{_name(c)} (retenue)\n{_fr(y)} %, p95 {_fr(x)} ms"
            place = {"xytext": (-9, 0), "ha": "right", "va": "center"}
        ax.annotate(text, (x, y), textcoords="offset points", fontsize=7.5, color=INK, **place)
    ax.set_xscale("log")
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 * 3)
    _log_ms(ax)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Latence p95 d'une requête à une critique (ms, échelle log, 4 cœurs CPU)", fontsize=8.5, color=MUTED)
    ax.set_ylabel(f"Exactitude sur les {_int(test['n'])} critiques de test (%)", fontsize=8.5, color=MUTED)
    ax.set_title("Exactitude contre latence, même modèle affiné (barres : IC à 95 %)", fontsize=10.5, color=INK,
                 loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "exactitude_latence.png", dpi=160)
    plt.close(fig)


def choice() -> None:
    """Écart d'exactitude à la référence (validation, IC apparié) contre latence p95, seuil de non-infériorité."""
    ch = json.loads((config.REPORTS / "choix.json").read_text())
    val = json.loads((config.REPORTS / "validation.json").read_text())["configurations"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.axhline(-100 * config.NON_INFERIORITY, color=MUTED, lw=1, ls="--")
    ax.axhline(0, color="#999999", lw=0.8)
    for r in ch["candidats"]:
        c, variant, max_len = r["configuration"], r["variante"], r["max_len"]
        ref = val[c].get("contre_reference", {"difference": 0.0, "ic_bas": 0.0, "ic_haut": 0.0})
        y, lo, hi = (100 * ref[k] for k in ("difference", "ic_bas", "ic_haut"))
        ax.errorbar(r["p95_ms"], y, yerr=[[y - lo], [hi - y]], fmt=MARKERS[max_len], ms=7, color=COLORS[variant],
                    ecolor=COLORS[variant], elinewidth=1.1, capsize=2.5, mec="white", mew=0.8,
                    alpha=1 if r["eligible"] else 0.45)
        if c == ch["choix"]["configuration"]:
            ax.annotate(f"retenue : {_name(c)}\np95 {_fr(r['p95_ms'])} ms, écart {_fr(y, 2)} pt",
                        (r["p95_ms"], hi), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.5, color=INK)
        elif c == choice_mod.REFERENCE:
            ax.annotate("référence", (r["p95_ms"], y), xytext=(14, 12), textcoords="offset points", ha="left",
                        va="bottom", fontsize=7.5, color=MUTED,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 1, "shrinkB": 4})
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + 0.22 * (y1 - y0))              # place pour l'étiquette de la configuration retenue
    _log_ms(ax)
    ax.text(ax.get_xlim()[0], -100 * config.NON_INFERIORITY, "  seuil de non-infériorité (−0,5 pt)", ha="left",
            va="bottom", fontsize=7.5, color=MUTED)
    ax.yaxis.set_major_formatter(COMMA)
    handles = [plt.Line2D([], [], color=COLORS[v], marker="s", ls="", ms=6, label=NAMES[v]) for v in config.VARIANTS]
    handles += [plt.Line2D([], [], color=MUTED, marker=m, ls="", ms=6, label=f"{k} tokens") for k, m in MARKERS.items()]
    handles += [plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=6, alpha=0.45, label="non éligible (pâle)")]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_xlabel("Latence p95 d'une requête à une critique (ms, échelle log, 4 cœurs CPU)", fontsize=8.5, color=MUTED)
    ax.set_ylabel("Écart à PyTorch FP32, 256 tokens (points)", fontsize=8.5, color=MUTED)
    ax.set_title(f"Écart d'exactitude sur la validation ({_int(ch['n_validation'])} critiques, IC apparié à 95 %) "
                 "contre latence", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "choix.png", dpi=160)
    plt.close(fig)


def latency() -> None:
    """p50 et p95 par variante, 1 fil et 4 fils, une critique par requête."""
    lat = [r for r in json.loads((config.REPORTS / "latence.json").read_text())
           if r["lot"] == 1 and r["max_len"] == config.MAX_LEN]
    variants = [v for v in COLORS if any(r["variante"] == v for r in lat)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, threads in zip(axes, config.THREADS, strict=True):
        for i, v in enumerate(variants):
            r = next(x for x in lat if x["variante"] == v and x["fils"] == threads)
            ax.plot([r["p50_ms"], r["p95_ms"]], [i, i], color=COLORS[v], lw=2)
            ax.scatter([r["p50_ms"]], [i], color=COLORS[v], s=36, zorder=3, edgecolors="white")
            ax.scatter([r["p95_ms"]], [i], color="white", s=36, zorder=3, edgecolors=COLORS[v], linewidths=1.6)
            ax.text(r["p95_ms"] * 1.12, i, f"{_fr(r['p50_ms'])} / {_fr(r['p95_ms'])} ms", va="center", fontsize=7.5,
                    color=INK)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(COMMA)
        ax.set_title(f"{threads} fil{'s' if threads > 1 else ''} de calcul", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("ms (échelle log) : p50 (plein) et p95 (creux)", fontsize=8, color=MUTED)
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 * 4)
        _style(ax)
    axes[0].set_yticks(range(len(variants)), [NAMES[v] for v in variants], fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Latence de bout en bout d'une requête à une critique (tokenisation comprise)", fontsize=10.5,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(config.REPORTS / "figures" / "latence.png", dpi=160)
    plt.close(fig)


def main() -> None:
    (config.REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    choice()
    pareto()
    latency()
