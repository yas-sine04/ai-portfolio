"""Compare les stratégies, choisit un seuil par coût métier, évalue sur la période de test.

Usage : python -m fraud.train
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from .config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TARGET
from .costs import fraud_cost, optimal_threshold
from .data import add_features, feature_columns, load_raw, temporal_split
from .metrics import bootstrap_ci, summary
from .models import IsolationForestScorer, strategies

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def main() -> dict:
    t0 = time.time()
    for d in (FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = add_features(load_raw())
    feats = feature_columns(df)
    train, valid, test = temporal_split(df)
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        print(f"{name:5s} {len(part):7d} transactions, {int(part[TARGET].sum()):3d} fraudes "
              f"({part[TARGET].mean():.3%})")

    Xtr, ytr = train[feats], train[TARGET]
    Xva, yva = valid[feats], valid[TARGET]
    Xte, yte = test[feats], test[TARGET]
    pos_weight = float((ytr == 0).sum() / ytr.sum())

    # 1) Comparaison des stratégies : entraînement sur le passé, évaluation sur la validation
    models = {"isolation_forest (non supervisé)": IsolationForestScorer()} | strategies(pos_weight)
    results, valid_probas, fitted = [], {}, {}
    for name, model in models.items():
        t = time.time()
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xva)[:, 1]
        valid_probas[name], fitted[name] = p, model
        row = {"strategy": name, **summary(yva, p), "fit_seconds": round(time.time() - t, 1)}
        results.append(row)
        print(f"  {name:34s} PR-AUC {row['pr_auc']:.4f}  ROC-AUC {row['roc_auc']:.4f}  "
              f"recall@0.1% {row['recall_at_0.1pct_alerts']:.3f}")

    lb = pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    lb.to_csv(REPORTS_DIR / "strategy_comparison.csv", index=False)
    best = lb.loc[0, "strategy"]
    model = fitted[best]
    print(f"Meilleure stratégie (PR-AUC validation) : {best}")

    # 2) Seuil choisi sur la validation (coût métier), jamais sur le test
    thr, _, grid, costs_valid = optimal_threshold(yva.values, valid_probas[best], valid["Amount"].values)
    print(f"Seuil optimal (coût, validation) : {thr:.4f}")

    # 3) Évaluation finale, une seule fois, sur la période de test
    p_test = model.predict_proba(Xte)[:, 1]
    pred = p_test >= thr
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    amount = test["Amount"].values
    fraud_amount = amount[yte.values == 1].sum()
    caught_amount = amount[(yte.values == 1) & pred].sum()
    test_metrics = {
        **summary(yte, p_test),
        "pr_auc_95ci": bootstrap_ci(yte.values, p_test),
        "threshold": thr,
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "alerts_per_10k_transactions": float(pred.mean() * 10_000),
        "fraud_amount_caught_share": float(caught_amount / fraud_amount),
        "cost_eur": {
            "model": fraud_cost(yte, pred, amount),
            "model_at_0.5": fraud_cost(yte, p_test >= 0.5, amount),
            "no_model": fraud_cost(yte, np.zeros_like(pred), amount),
            "review_everything": fraud_cost(yte, np.ones_like(pred), amount),
        },
    }
    c = test_metrics["cost_eur"]
    test_metrics["cost_reduction_vs_no_model"] = 1 - c["model"] / c["no_model"]

    # 4) Figures
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for name in lb["strategy"]:
        prec, rec, _ = precision_recall_curve(yva, valid_probas[name])
        ax.plot(rec, prec, lw=2.2 if name == best else 1, alpha=1 if name == best else 0.6,
                label=f"{name} ({lb.set_index('strategy').loc[name, 'pr_auc']:.3f})")
    ax.set(title="Précision / rappel par stratégie (validation)", xlabel="Rappel", ylabel="Précision")
    ax.legend(fontsize=7.5, loc="lower left")

    ax = axes[1]
    ax.semilogx(grid, np.array(costs_valid) / 1000, color="#2563eb", lw=2)
    ax.axvline(thr, color="#ea580c", ls="--", label=f"seuil = {thr:.4f}")
    ax.axvline(0.5, color="#9ca3af", ls=":", label="seuil naïf 0.5")
    ax.set(title="Coût total selon le seuil (validation)", xlabel="Seuil (log)", ylabel="Coût (k€)")
    ax.legend()

    ax = axes[2]
    bins = np.logspace(-6, 0, 60)
    for cls, label, color in [(0, "légitime", "#9ca3af"), (1, "fraude", "#dc2626")]:
        s_cls = np.clip(p_test[yte.values == cls], 1e-6, 1)
        # Poids 1/n : chaque classe somme à 100 %, comparable malgré le ratio 1:750
        ax.hist(s_cls, bins=bins, weights=np.full(len(s_cls), 100 / len(s_cls)), alpha=0.65,
                color=color, label=f"{label} (n={len(s_cls)})")
    ax.axvline(thr, color="#ea580c", ls="--", label="seuil")
    ax.set_xscale("log")
    ax.set(title="Distribution des scores par classe (test)", xlabel="Score de fraude (log)",
           ylabel="% des transactions de la classe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "evaluation.png", bbox_inches="tight")
    plt.close(fig)

    # 5) Importances
    est = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(est, "feature_importances_"):
        imp = pd.Series(est.feature_importances_, index=feats).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        imp.plot.barh(ax=ax, color="#2563eb")
        ax.set_title(f"Top 15 features ({best})")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
        plt.close(fig)

    joblib.dump({"model": model, "threshold": thr, "features": feats, "strategy": best},
                MODELS_DIR / "fraud_model.joblib")
    report = {"best_strategy": best, "test_metrics": test_metrics,
              "validation_leaderboard": lb.round(4).to_dict(orient="records"),
              "runtime_seconds": round(time.time() - t0, 1)}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(test_metrics, indent=2))
    return report


if __name__ == "__main__":
    main()
