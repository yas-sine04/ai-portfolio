"""Figures du README, construites à partir des runs MLflow et des rapports (python -m taxi_eta.figures)."""
from __future__ import annotations

import json
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

LABELS = {
    "reference-mediane-globale": "Médiane globale",
    "reference-mediane-paire": "Médiane par paire de zones",
    "reference-mediane-paire-tranche": "Médiane par paire\net tranche horaire",
    "ridge-log": "Ridge (log)",
    "lgbm-defaut": "LightGBM par défaut",
    "lgbm-optuna": "LightGBM réglé (Optuna)",
    "lgbm-defaut-FUITE-distance-mesuree": "Fuite : + distance mesurée\n(connue seulement à l'arrivée)",
}
GROUP_LABELS = {"zones": "zones", "temps": "date et heure", "geometrie": "géométrie des zones",
                "passagers": "passagers"}
BLUE, GREY, LIGHT, RED = "#2a6f97", "#8d99a6", "#c9d1d9", "#a23e48"
OBJ_COLORS = {"l2_log": "#2a6f97", "l2": "#8d99a6", "l1": "#d17a22", "huber": "#a23e48"}
OBJ_LABELS = {"l2_log": "carrés sur log(durée)", "l2": "carrés", "l1": "valeur absolue", "huber": "Huber"}


def dev_runs() -> pd.DataFrame:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT], filter_string="tags.etape = 'dev'",
                              max_results=1000)
    return runs.set_index("tags.mlflow.runName")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def comparison(runs: pd.DataFrame, path) -> None:
    names = [n for n in LABELS if n in runs.index]
    mae = runs.loc[names, "metrics.val_mae"].to_numpy()
    lo = runs.loc[names, "metrics.val_mae_ic_bas"].to_numpy()
    hi = runs.loc[names, "metrics.val_mae_ic_haut"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, n in enumerate(names):
        color = RED if "FUITE" in n else (BLUE if n == "lgbm-optuna" else (GREY if n.startswith("reference") else "#7fa7c4"))
        ax.barh(i, mae[i], color=color, hatch="//" if "FUITE" in n else None, edgecolor="white")
        ax.errorbar(mae[i], i, xerr=[[mae[i] - lo[i]], [hi[i] - mae[i]]], color="#333", capsize=3, lw=1)
        ax.text(hi[i] + 0.08, i, f"{mae[i]:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), [LABELS[n] for n in names], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Erreur absolue moyenne sur février 2024 (minutes), IC 95 % par bootstrap de jours")
    ax.set_xlim(0, max(hi) + 0.8)
    _style(ax)
    ax.set_title("Validation : durée des courses, 2,9 millions de courses de février", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ablations(runs: pd.DataFrame, path) -> None:
    ref = runs.loc["lgbm-defaut", "metrics.val_mae"]
    rows = [(GROUP_LABELS[g], runs.loc[f"lgbm-defaut-sans-{g}", "metrics.val_mae"] - ref)
            for g in GROUP_LABELS if f"lgbm-defaut-sans-{g}" in runs.index]
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (label, d) in enumerate(rows):
        ax.barh(i, d, color=BLUE if d > 0 else LIGHT)
        ax.text(d + (0.02 if d >= 0 else -0.02), i, f"{d:+.2f} min", va="center", ha="left" if d >= 0 else "right",
                fontsize=9)
    ax.set_yticks(range(len(rows)), [f"sans {r[0]}" for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Hausse de la MAE de validation quand on retire le groupe (minutes)")
    ax.set_xlim(min(0, min(r[1] for r in rows)) - 0.02, max(r[1] for r in rows) + 0.2)
    _style(ax)
    ax.set_title(f"Ablations, à partir du LightGBM par défaut (MAE {ref:.2f} min)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def optuna_history(path) -> None:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    parent = mlflow.search_runs(experiment_names=[config.EXPERIMENT],
                                filter_string="tags.mlflow.runName = 'optuna-lgbm'").iloc[0]
    local = mlflow.artifacts.download_artifacts(run_id=parent["run_id"], artifact_path="historique_optuna.json")
    hist = pd.DataFrame(json.load(open(local)))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for obj in OBJ_LABELS:
        g = hist[hist["objectif"] == obj]
        if len(g):
            ax.scatter(g["essai"], g["mae"], s=22, color=OBJ_COLORS[obj], label=f"perte : {OBJ_LABELS[obj]}",
                       zorder=3)
    best = hist["mae"].cummin()
    ax.step(hist["essai"], best, where="post", color="#333", lw=1.2, label="meilleur jusqu'ici")
    ax.set_xlabel("Essai Optuna (échantillonneur TPE)")
    ax.set_ylabel("MAE (min), échantillon\nde validation")
    top = hist["mae"].quantile(0.9)
    ax.set_ylim(hist["mae"].min() - 0.05, top + 0.1)
    n_out = int((hist["mae"] > top + 0.1).sum())
    if n_out:
        ax.text(0.99, 0.97, f"{n_out} essai(s) au-dessus, hors cadre", transform=ax.transAxes, ha="right",
                va="top", fontsize=8, color="#555")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _style(ax)
    ax.set_title(f"Recherche d'hyperparamètres : {len(hist)} essais, chacun tracé comme un run MLflow enfant",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def by_hour(path) -> None:
    out = json.loads((config.REPORTS / "metrics_test.json").read_text())
    h = out["mae_par_heure"]
    hours = np.arange(24)
    champ = [h[str(i)]["champion"] for i in hours]
    ref = [h[str(i)]["reference"] for i in hours]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(hours, ref, "-o", ms=3, color=GREY, label="Médiane par paire et tranche horaire")
    ax.plot(hours, champ, "-o", ms=3, color=BLUE, label="Champion (LightGBM)")
    ax.set_xticks(range(0, 24, 2), [f"{i} h" for i in range(0, 24, 2)], fontsize=8)
    ax.set_ylabel("MAE (minutes)")
    ax.set_ylim(0, max(ref) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    ax.set_title("Test (mars 2024, lu une fois) : erreur selon l'heure de prise en charge", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    runs = dev_runs()
    comparison(runs, config.FIGURES / "comparaison_validation.png")
    ablations(runs, config.FIGURES / "ablations.png")
    optuna_history(config.FIGURES / "optuna_historique.png")
    if (config.REPORTS / "metrics_test.json").exists():
        by_hour(config.FIGURES / "erreur_par_heure_test.png")
    print("figures écrites dans", config.FIGURES)


if __name__ == "__main__":
    main()
