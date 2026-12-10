"""Choix automatique d'une visualisation selon la forme du résultat, rendu en PNG (matplotlib).

- une seule valeur → indicateur (KPI) ;
- (date ou année, nombre) avec au moins 3 lignes → courbe ;
- (catégorie, nombre) avec 2 à 30 lignes → barres horizontales triées ;
- sinon → tableau seul (un graphique illisible est pire que pas de graphique).
"""
from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass

DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?([ T].*)?$")
MAX_BARS = 30


@dataclass
class ChartSpec:
    kind: str                  # "kpi", "line", "bar", "table", "empty"
    x: int = 0
    y: int = 1
    title: str = ""


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_date(v) -> bool:
    if isinstance(v, str):
        return bool(DATE_RE.match(v.strip()))
    return isinstance(v, int) and not isinstance(v, bool) and 1800 <= v <= 2100


def choose(columns: list[str], rows: list[tuple]) -> ChartSpec:
    if not rows:
        return ChartSpec("empty")
    if len(rows) == 1 and len(columns) == 1:
        return ChartSpec("kpi", 0, 0)
    if len(columns) < 2:
        return ChartSpec("table")
    nums = [j for j in range(len(columns)) if all(_is_num(r[j]) or r[j] is None for r in rows)
            and any(_is_num(r[j]) for r in rows)]
    if not nums:
        return ChartSpec("table")
    # Axe temporel : une colonne dont toutes les valeurs ressemblent à des dates ou des années.
    dates = [j for j in range(len(columns)) if all(r[j] is not None and _is_date(r[j]) for r in rows)]
    for x in dates:
        y = next((k for k in nums if k != x), None)
        if y is not None and len(rows) >= 3:
            return ChartSpec("line", x, y)
    cats = [j for j in range(len(columns)) if j not in nums]
    if cats and 2 <= len(rows) <= MAX_BARS:
        return ChartSpec("bar", cats[0], nums[0])
    return ChartSpec("table")


def render_png(columns: list[str], rows: list[tuple], spec: ChartSpec, title: str = "") -> str | None:
    """PNG encodé en base64, ou None pour un tableau seul."""
    if spec.kind in ("table", "empty"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue = "#2a6f97"
    if spec.kind == "kpi":
        fig, ax = plt.subplots(figsize=(4, 1.6))
        v = rows[0][0]
        txt = f"{v:,.4g}".replace(",", " ") if _is_num(v) else str(v)
        ax.text(0.5, 0.55, txt, ha="center", va="center", fontsize=30, color=blue)
        ax.text(0.5, 0.08, columns[0], ha="center", fontsize=9, color="#555")
        ax.axis("off")
    elif spec.kind == "line":
        data = sorted((str(r[spec.x]), r[spec.y]) for r in rows if r[spec.y] is not None)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot([d[0] for d in data], [d[1] for d in data], marker="o", ms=3, color=blue)
        ax.set_xlabel(columns[spec.x])
        ax.set_ylabel(columns[spec.y])
        step = max(1, len(data) // 12)
        ax.set_xticks(range(0, len(data), step), [data[i][0] for i in range(0, len(data), step)], rotation=45,
                      ha="right", fontsize=8)
    else:
        data = sorted(((str(r[spec.x]), r[spec.y] or 0) for r in rows), key=lambda d: d[1])
        fig, ax = plt.subplots(figsize=(7, max(2.2, 0.28 * len(data) + 0.8)))
        labels = [d[0] if len(d[0]) <= 40 else d[0][:39] + "…" for d in data]
        ax.barh(labels, [d[1] for d in data], color=blue)
        ax.set_xlabel(columns[spec.y])
        ax.tick_params(axis="y", labelsize=8)
    if spec.kind != "kpi":
        ax.spines[["top", "right"]].set_visible(False)
        if title:
            ax.set_title(title, fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()
