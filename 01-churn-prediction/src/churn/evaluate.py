"""Métriques et figures d'évaluation."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from .business import best_threshold

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#9ca3af"


def lift_at(y_true: np.ndarray, proba: np.ndarray, frac: float) -> float:
    """Taux de churn dans le top `frac` des scores / taux de churn global."""
    n = max(1, int(len(proba) * frac))
    top = np.argsort(-proba)[:n]
    return float(y_true[top].mean() / y_true.mean())


def classification_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def plot_all(y, proba, threshold, monthly_charges, out: Path, model_name: str) -> None:
    out = Path(out)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

    fpr, tpr, _ = roc_curve(y, proba)
    ax = axes[0, 0]
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"ROC-AUC = {roc_auc_score(y, proba):.3f}")
    ax.plot([0, 1], [0, 1], "--", color=GREY)
    ax.set(title="Courbe ROC", xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs")
    ax.legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y, proba)
    ax = axes[0, 1]
    ax.plot(rec, prec, color=BLUE, lw=2, label=f"PR-AUC = {average_precision_score(y, proba):.3f}")
    ax.axhline(y.mean(), ls="--", color=GREY, label=f"Aléatoire = {y.mean():.3f}")
    ax.set(title="Précision / Rappel", xlabel="Rappel", ylabel="Précision")
    ax.legend()

    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=10, strategy="quantile")
    ax = axes[0, 2]
    ax.plot(mean_pred, frac_pos, "o-", color=BLUE, label="Modèle")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Parfaitement calibré")
    ax.set(title="Calibration", xlabel="Probabilité prédite", ylabel="Fréquence observée")
    ax.legend()

    _, _, grid, profits = best_threshold(y, proba, monthly_charges)
    ax = axes[1, 0]
    ax.plot(grid, profits / 1000, color=BLUE, lw=2)
    ax.axvline(threshold, color=ORANGE, ls="--", label=f"Seuil retenu = {threshold:.2f}")
    ax.axhline(0, color=GREY, lw=1)
    ax.set(title="Profit de la campagne (jeu de test)", xlabel="Seuil de décision", ylabel="Profit net (k$)")
    ax.legend()

    cm = confusion_matrix(y, (proba >= threshold).astype(int))
    ax = axes[1, 1]
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    ax.set(title=f"Matrice de confusion (seuil {threshold:.2f})", xticks=[0, 1], yticks=[0, 1],
           xticklabels=["Reste", "Part"], yticklabels=["Reste", "Part"], xlabel="Prédit", ylabel="Réel")

    order = np.argsort(-proba)
    deciles = np.array_split(y[order], 10)
    lifts = [d.mean() / y.mean() for d in deciles]
    ax = axes[1, 2]
    ax.bar(range(1, 11), lifts, color=[BLUE] * 3 + [GREY] * 7)
    ax.axhline(1, color=ORANGE, ls="--")
    ax.set(title="Lift par décile de score", xlabel="Décile (1 = plus risqué)", ylabel="Lift", xticks=range(1, 11))

    fig.suptitle(f"Évaluation sur le jeu de test : {model_name}", fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(lb: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, m in zip(axes, ["roc_auc", "pr_auc"]):
        d = lb.sort_values(f"cv_{m}")
        ax.barh(d["model"], d[f"cv_{m}"], xerr=d[f"cv_{m}_std"], color=BLUE, alpha=0.85)
        lo = d[f"cv_{m}"].min() - 0.05
        ax.set_xlim(lo, min(1, d[f"cv_{m}"].max() + 0.03))
        ax.set_title(f"{m.upper().replace('_', '-')} (CV 5 folds)")
    fig.tight_layout()
    fig.savefig(Path(out) / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)
