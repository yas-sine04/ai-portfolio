"""Explications SHAP regroupées par variable métier d'origine.

Le préprocessing one-hot éclate `contract` en 3 colonnes. Pour un humain, la bonne unité est la
variable d'origine : on somme les valeurs SHAP des colonnes issues d'une même variable
(propriété d'additivité de SHAP).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

LABELS_FR = {
    "contract": "type de contrat", "tenure": "ancienneté", "monthly_charges": "facture mensuelle",
    "total_charges": "montant total payé", "internet_service": "type d'internet",
    "payment_method": "moyen de paiement", "online_security": "sécurité en ligne",
    "tech_support": "support technique", "paperless_billing": "facture dématérialisée",
    "n_services": "nombre de services", "avg_monthly_spend": "dépense mensuelle moyenne",
    "tenure_bucket": "tranche d'ancienneté", "is_month_to_month": "contrat sans engagement",
    "auto_payment": "paiement automatique", "senior_citizen": "client senior",
    "dependents": "personnes à charge", "partner": "en couple", "streaming_tv": "streaming TV",
    "streaming_movies": "streaming films", "online_backup": "sauvegarde en ligne",
    "device_protection": "protection d'appareil", "multiple_lines": "lignes multiples",
    "phone_service": "service téléphonique", "gender": "genre",
}


# Concepts métier : regroupe les variables redondantes qui se partagent l'attribution
CONCEPTS = {
    "engagement (contrat)": ["contract", "is_month_to_month"],
    "ancienneté": ["tenure", "tenure_bucket", "total_charges"],
    "prix": ["monthly_charges", "avg_monthly_spend"],
    "offre internet": ["internet_service"],
    "services de protection": ["online_security", "tech_support", "device_protection", "online_backup"],
    "divertissement": ["streaming_tv", "streaming_movies"],
    "facturation et paiement": ["payment_method", "auto_payment", "paperless_billing"],
    "profil du foyer": ["senior_citizen", "partner", "dependents", "gender"],
    "téléphonie": ["phone_service", "multiple_lines"],
    "nombre de services": ["n_services"],
}

VALUE_FR = {"Yes": "oui", "No": "non", "Month-to-month": "sans engagement", "One year": "1 an",
            "Two year": "2 ans", "Fiber optic": "fibre", "No internet service": "pas d'internet",
            "Electronic check": "chèque électronique", "Mailed check": "chèque postal",
            "Bank transfer (automatic)": "virement automatique",
            "Credit card (automatic)": "carte bancaire automatique"}
BINARY_FEATURES = {"is_month_to_month", "auto_payment"}
MONEY_FEATURES = {"monthly_charges", "avg_monthly_spend", "total_charges"}


def to_concepts(grouped: pd.DataFrame) -> pd.DataFrame:
    """Somme les contributions SHAP par concept métier (additivité)."""
    return pd.DataFrame({c: grouped[[f for f in fs if f in grouped]].sum(axis=1)
                         for c, fs in CONCEPTS.items()}, index=grouped.index)


def feature_groups(pipeline: Pipeline) -> dict[str, list[int]]:
    """Variable d'origine -> indices des colonnes transformées correspondantes."""
    prep = pipeline.named_steps["prep"]
    out_names = list(prep.get_feature_names_out())
    groups: dict[str, list[int]] = {}
    for name, _, cols in prep.transformers_:
        if name == "remainder":
            continue
        if name == "cat":
            ohe = prep.named_transformers_["cat"]
            for col, cats in zip(cols, ohe.categories_):
                prefix = f"{col}_"
                groups[col] = [i for i, n in enumerate(out_names)
                               if n.startswith(prefix) and n[len(prefix):] in set(map(str, cats))]
        else:
            for col in cols:
                groups[col] = [out_names.index(col)]
    return groups


@dataclass
class ChurnExplainer:
    pipeline: Pipeline
    background: pd.DataFrame

    def __post_init__(self):
        self.prep = self.pipeline.named_steps["prep"]
        self.model = self.pipeline.named_steps["model"]
        self.groups = feature_groups(self.pipeline)
        bg = self.prep.transform(self.background)
        # Explications en log-odds (espace additif du modèle), avec un fond interventionnel
        self.tree = shap.TreeExplainer(self.model, data=shap.sample(bg, 100, random_state=0),
                                       feature_perturbation="interventional", model_output="raw")

    def shap_values(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """Valeurs SHAP regroupées par variable d'origine (log-odds) et valeur de base."""
        raw = np.asarray(self.tree.shap_values(self.prep.transform(X)))
        if raw.ndim == 3:   # certaines versions renvoient (n, features, classes)
            raw = raw[..., 1]
        grouped = pd.DataFrame({g: raw[:, idx].sum(axis=1) for g, idx in self.groups.items()}, index=X.index)
        base = self.tree.expected_value
        base = float(np.atleast_1d(base)[-1])
        return grouped, base

    def reasons(self, row: pd.DataFrame, top_k: int = 3) -> list[dict]:
        """Top concepts métier qui pèsent sur le risque, formulés en langage clair.

        On raisonne par concept (pas par variable) pour ne pas répéter deux fois la même raison
        quand des variables redondantes (contrat / sans engagement) se partagent l'effet.
        """
        sv, _ = self.shap_values(row)
        feats = sv.iloc[0]
        concepts = to_concepts(sv).iloc[0].sort_values(key=np.abs, ascending=False)
        out = []
        for concept, val in concepts.head(top_k).items():
            members = [f for f in CONCEPTS[concept] if f in feats.index]
            main = max(members, key=lambda f: abs(feats[f]))  # variable la plus parlante du concept
            value = row.iloc[0][main]
            out.append({
                "concept": concept,
                "feature": main,
                "value": value.item() if hasattr(value, "item") else value,
                "impact_log_odds": round(float(val), 4),
                "direction": "augmente" if val > 0 else "diminue",
                "text": f"{LABELS_FR.get(main, main).capitalize()} : {format_value(main, value)} "
                        f"({'augmente' if val > 0 else 'diminue'} le risque)",
            })
        return out


def format_value(feature: str, v) -> str:
    """Valeur lisible par un conseiller client."""
    if feature in BINARY_FEATURES:
        return "oui" if int(v) == 1 else "non"
    if feature == "tenure":
        return f"{int(v)} mois"
    if feature in MONEY_FEATURES:
        return f"{float(v):.0f} $"
    if feature == "n_services":
        return str(int(v))
    return VALUE_FR.get(str(v), str(v))
