"""Figure du README : chronologie de la démonstration, depuis reports/demo_series.csv et reports/demo.json."""
from __future__ import annotations

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import config  # noqa: E402

BLUE, RED, GREY, INK, MUTED, GRID = "#257de0", "#c0392b", "#8a8f98", "#222222", "#666666", "#e5e5e5"
THRESHOLD = 3.817
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def _spans(minutes: pd.Series, flag: pd.Series) -> list[tuple[float, float]]:
    out, start = [], None
    for m, f in zip(minutes, flag, strict=True):
        if f and start is None:
            start = m
        elif not f and start is not None:
            out.append((start, m))
            start = None
    if start is not None:
        out.append((start, minutes.iloc[-1]))
    return out


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


MONTHS_FR = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def _week_label(label: str) -> str:
    """« semaine du 2024-12-09 » → « 9 déc. 2024 » (les autres libellés restent tels quels)."""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})$", label)
    return f"{int(m[3])} {MONTHS_FR[int(m[2]) - 1]} {m[1]}" if m else label


def _fr(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _run_label(run: dict) -> str:
    v, champ, cand = run.get("candidat"), run.get("mae_champion"), run.get("mae_candidat")
    decision = {"promu": "promu", "refuse": "refusé", "echec": "échec", "abandon": "abandon"}.get(
        run.get("decision"), run.get("decision", "?"))
    if run.get("decision") == "inchange":
        return f"pipeline : rien de neuf depuis le refus de v{run.get('candidat_refuse')}"
    if v is None:                                       # pas de candidat : abandon ou échec avant l'entraînement
        return f"pipeline : {decision}"
    out = f"réentraînement v{v} : {decision}"
    if cand is not None and champ is not None:
        out += f"\nMAE : candidat {_fr(cand)} min, champion {_fr(champ)} min"
    if run.get("refus"):
        out += "\ncontrôle en échec :\n" + "\n".join(run["refus"])
    return out


def chronologie(phases: list[tuple[str, str]] | None = None) -> None:
    s = pd.read_csv(config.REPORTS / "demo_series.csv", parse_dates=["horodatage"])
    demo = json.loads((config.REPORTS / "demo.json").read_text())
    t0 = s["horodatage"].iloc[0]
    m = (s["horodatage"] - t0).dt.total_seconds() / 60
    mae = s["mae"].where(s["mae"] > 0)                       # 0 : fenêtre de retours encore vide
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
    top = max(mae.max() * 1.15, THRESHOLD + 0.8)
    pending = _spans(m, s["alerte_attente"].fillna(0) > 0)
    firing = _spans(m, s["alerte_active"].fillna(0) > 0)
    for lo, hi in pending:
        a1.axvspan(lo, hi, color=RED, alpha=0.05, lw=0)
    for lo, hi in firing:
        a1.axvspan(lo, hi, color=RED, alpha=0.12, lw=0)
    if pending:
        a1.text(pending[0][0] + 0.3, top * 0.05, "alerte en attente (10 min)", fontsize=7.5, color=RED)
    if firing:
        a1.text(firing[0][0] + 0.3, top * 0.05, "alerte déclenchée → contrôleur", fontsize=7.5, color=RED)
    runs = _spans(m, s["pipeline"].fillna(0) > 0)
    for (lo, hi), run in zip(runs, demo["executions"], strict=False):
        a1.broken_barh([(lo, hi - lo)], (top * 0.17, top * 0.04), color=GREY, lw=0)
        a1.text(lo, top * 0.23, _run_label(run), fontsize=7.5, color=INK, va="bottom", linespacing=1.4)
    for ax in [a2]:
        for lo, hi in runs:
            ax.axvspan(lo, hi, color=GREY, alpha=0.25, lw=0)
    a1.plot(m, mae, color=BLUE, lw=1.8)
    a1.axhline(THRESHOLD, color=RED, lw=1, ls="--")
    a1.text(m.iloc[-1], THRESHOLD - 0.1, "seuil d'alerte : 3,817 min", fontsize=7.5, color=INK, ha="right", va="top")
    a1.set_ylabel("MAE glissante (min)\n2 000 derniers retours", fontsize=8.5, color=MUTED)
    a1.yaxis.set_major_formatter(COMMA)
    a1.set_ylim(0, top)
    for label, when in (phases or []):
        x = (pd.Timestamp(when) - t0).total_seconds() / 60
        a1.axvline(x, color=MUTED, lw=0.8, ls=":")
        a1.text(x + 0.3, top * 0.97, _week_label(label), fontsize=7.5, color=INK, va="top")
    v = s["version"].ffill()
    a2.step(m, v, where="post", color=INK, lw=1.6)
    first = v.first_valid_index()
    if first is not None:
        a2.text(m[first] + 0.3, v[first] + 0.15, f"v{int(v[first])}", fontsize=7.5, color=INK)
    for ch in demo["changements_de_version"]:
        x = (pd.Timestamp(ch["horodatage"]) - t0).total_seconds() / 60
        a2.text(x + 0.3, ch["version"] + 0.15, f"v{ch['version']}", fontsize=7.5, color=INK)
    a2.set_ylim(v.min() - 0.6, v.max() + 0.9)
    a2.set_yticks(sorted({int(x) for x in v.dropna().unique()}))
    a2.set_ylabel("version servie", fontsize=8.5, color=MUTED)
    a2.set_xlabel("minutes depuis le début de la démonstration (horloge réelle)", fontsize=8.5, color=MUTED)
    for ax in (a1, a2):
        _style(ax)
    a1.set_title("Démonstration en direct : MAE glissante, alerte, réentraînements (gris) et version servie ; "
                 "en haut, la semaine rejouée", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    (config.REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(config.REPORTS / "figures" / "chronologie.png", dpi=150)
    plt.close(fig)


def main() -> None:
    demo = json.loads((config.REPORTS / "demo.json").read_text())
    chronologie(demo.get("phases"))
