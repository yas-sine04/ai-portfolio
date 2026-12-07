"""Rapport d'explicabilité et d'analyse d'erreurs du modèle de churn (projet 01).

Usage : python -m churn_explain.analyze
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from churn.config import MODELS_DIR, RANDOM_STATE, TEST_SIZE
from churn.data import load_dataset, split_xy

from .explainer import LABELS_FR, ChurnExplainer, format_value, to_concepts

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPORTS = PROJECT_DIR / "reports"
FIG = REPORTS / "figures"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
RED, BLUE, GREY = "#dc2626", "#2563eb", "#9ca3af"


def label(f: str) -> str:
    return LABELS_FR.get(f, f)


def segment_report(X: pd.DataFrame, y: pd.Series, proba: np.ndarray, thr: float, col: str) -> pd.DataFrame:
    rows = []
    for seg, idx in X.groupby(col, observed=True).groups.items():
        yt, p = y.loc[idx].values, proba[X.index.get_indexer(idx)]
        pred = p >= thr
        rows.append({
            "segment": f"{col}={seg}", "n": len(idx), "churn_rate": yt.mean(),
            "predicted_rate": pred.mean(), "mean_proba": p.mean(),
            "roc_auc": roc_auc_score(yt, p) if 0 < yt.mean() < 1 else np.nan,
            "recall": recall_score(yt, pred, zero_division=0),
            "precision": precision_score(yt, pred, zero_division=0),
        })
    return pd.DataFrame(rows)


def main() -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODELS_DIR / "churn_model.joblib")
    df = load_dataset()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)  # même split que le projet 01
    thr = bundle["threshold"]
    proba = bundle["pipeline"].predict_proba(X_test)[:, 1]

    expl = ChurnExplainer(bundle["explain_pipeline"], X_train)
    sv, base = expl.shap_values(X_test)

    # Vérification d'additivité : base + Σ SHAP = log-odds du modèle (contrôle d'exactitude)
    raw = bundle["explain_pipeline"].predict_proba(X_test)[:, 1]
    logit = np.log(raw / (1 - raw))
    additivity_err = float(np.abs(base + sv.sum(axis=1).values - logit).max())
    print(f"Erreur max d'additivité SHAP : {additivity_err:.2e}")

    # 1) Importance globale : SHAP vs permutation (deux méthodes indépendantes)
    shap_imp = sv.abs().mean().sort_values(ascending=False)
    concept_imp = to_concepts(sv).abs().mean().sort_values(ascending=False)
    perm = permutation_importance(bundle["pipeline"], X_test, y_test, scoring="average_precision",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    perm_imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
    top = shap_imp.head(12).index[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    axes[0].barh([label(f) for f in top], shap_imp[top], color=BLUE)
    axes[0].set_title("SHAP par variable : moyenne |contribution|")
    axes[1].barh([label(f) for f in top], perm_imp.reindex(top), color=GREY)
    axes[1].set_title("Permutation : perte de PR-AUC si on mélange la variable")
    ci = concept_imp[::-1]
    axes[2].barh(ci.index, ci.values, color="#7c3aed")
    axes[2].set_title("SHAP par concept métier (variables redondantes regroupées)")
    fig.tight_layout()
    fig.savefig(FIG / "global_importance.png", bbox_inches="tight")
    plt.close(fig)
    rank_corr = float(pd.concat([shap_imp.rank(), perm_imp.rank()], axis=1).corr(method="spearman").iloc[0, 1])

    # 2) Beeswarm maison sur les variables regroupées (couleur = valeur haute/basse ou catégorie à risque)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    rng = np.random.default_rng(0)
    for i, f in enumerate(top):
        vals = X_test[f]
        if pd.api.types.is_numeric_dtype(vals):
            c = (vals.rank(pct=True)).values
        else:  # catégorie : couleur = taux de churn de la catégorie dans le train
            rate = y_train.groupby(X_train[f]).mean()
            c = vals.map(rate).fillna(rate.mean()).rank(pct=True).values
        ax.scatter(sv[f], i + rng.uniform(-0.28, 0.28, len(sv)), c=c, cmap="coolwarm", s=6, alpha=0.7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(top)), [label(f) for f in top])
    ax.set_xlabel("Contribution SHAP au risque de churn (log-odds)")
    ax.set_title("Effet de chaque variable par client (rouge = valeur élevée / catégorie à risque)")
    fig.tight_layout()
    fig.savefig(FIG / "shap_beeswarm.png", bbox_inches="tight")
    plt.close(fig)

    # 3) Dépendances : comment le risque varie avec l'ancienneté et la facture
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, f in zip(axes[:2], ["tenure", "monthly_charges"]):
        ax.scatter(X_test[f], sv[f], s=8, alpha=0.5,
                   c=(X_test["contract"] == "Month-to-month").map({True: RED, False: BLUE}))
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xlabel=label(f) + (" (mois)" if f == "tenure" else " ($)"), ylabel="contribution SHAP",
               title=f"Effet de : {label(f)}")
    axes[0].scatter([], [], c=RED, label="sans engagement")
    axes[0].scatter([], [], c=BLUE, label="engagement 1-2 ans")
    axes[0].legend()
    order = sv.groupby(X_test["contract"])["contract"].mean().sort_values()
    axes[2].bar(order.index, order.values, color=[BLUE, BLUE, RED])
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set(title="Effet moyen du type de contrat", ylabel="contribution SHAP moyenne")
    fig.tight_layout()
    fig.savefig(FIG / "dependence.png", bbox_inches="tight")
    plt.close(fig)

    # 4) Explications locales de 3 clients types
    order_idx = np.argsort(proba)
    cases = {"risque élevé": order_idx[-1], "cas limite": int(np.argmin(np.abs(proba - thr))),
             "risque faible": order_idx[0]}
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    local = {}
    for ax, (name, i) in zip(axes, cases.items()):
        row = X_test.iloc[[i]]
        s = sv.iloc[i].sort_values(key=np.abs, ascending=False).head(8)[::-1]
        ax.barh([f"{label(f)} : {format_value(f, row.iloc[0][f])}" for f in s.index], s.values,
                color=[RED if v > 0 else BLUE for v in s.values])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"Client {name} : P(churn) = {proba[i]:.0%}  (réel : {'part' if y_test.iloc[i] else 'reste'})")
        ax.tick_params(axis="y", labelsize=8)
        local[name] = {"customer_index": int(X_test.index[i]), "proba": float(proba[i]),
                       "actual_churn": int(y_test.iloc[i]), "reasons": expl.reasons(row)}
    fig.tight_layout()
    fig.savefig(FIG / "local_explanations.png", bbox_inches="tight")
    plt.close(fig)

    # 5) Analyse d'erreurs par segment
    seg = pd.concat([segment_report(X_test, y_test, proba, thr, c)
                     for c in ["contract", "internet_service", "tenure_bucket", "payment_method", "senior_citizen", "gender",
                               "partner", "dependents"]],
                    ignore_index=True).round(3)
    seg.to_csv(REPORTS / "segment_analysis.csv", index=False)

    pred = proba >= thr
    fn, fp = (y_test.values == 1) & ~pred, (y_test.values == 0) & pred
    profile = pd.DataFrame({
        "faux négatifs (churners manqués)": X_test[fn][["tenure", "monthly_charges", "n_services"]].mean(),
        "vrais positifs": X_test[(y_test.values == 1) & pred][["tenure", "monthly_charges", "n_services"]].mean(),
        "faux positifs": X_test[fp][["tenure", "monthly_charges", "n_services"]].mean(),
    }).round(1)
    fn_contract = X_test[fn]["contract"].value_counts(normalize=True).round(3).to_dict()

    report = {
        "shap_additivity_max_error": additivity_err,
        "global_importance_shap": shap_imp.round(4).to_dict(),
        "concept_importance_shap": concept_imp.round(4).to_dict(),
        "global_importance_permutation_pr_auc": perm_imp.round(4).to_dict(),
        "spearman_shap_vs_permutation": rank_corr,
        "local_explanations": local,
        "false_negative_profile": profile.to_dict(),
        "false_negative_contract_mix": fn_contract,
        "segments": seg.to_dict(orient="records"),
    }
    (REPORTS / "explainability.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(shap_imp.head(8).round(3).to_string())
    print(concept_imp.round(3).to_string())
    print(f"Corrélation de rang SHAP / permutation : {rank_corr:.2f}")
    print(seg[["segment", "n", "churn_rate", "roc_auc", "recall", "precision"]].to_string(index=False))
    print(profile.to_string())
    print(json.dumps(local, indent=1, ensure_ascii=False, default=str))
    return report


if __name__ == "__main__":
    main()
