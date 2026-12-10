"""Les alertes de dérive annoncent-elles les baisses de performance ? Analyse fixée avant le rejeu.

1. Pour chaque détecteur, matrice de confusion contre l'alerte de performance de la même semaine.
2. Corrélation de rang entre chaque score de dérive et le rapport MAE / MAE de référence, avec un
   intervalle par bootstrap de blocs de 4 semaines (les semaines voisines se ressemblent).
3. Péage urbain : différence de différences du biais (courses internes à la zone de péage contre le reste),
   2025 contre 2024, mêmes semaines de mars à décembre, intervalle par bootstrap de jours.
4. Part des courses sans nombre de passagers, mois par mois (explique la dérive de la colonne passagers).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from taxi_eta import data

from . import config

DETECTORS = {"alerte_derive": "dérive des entrées (Evidently, ≥ 50 % des colonnes)",
             "alerte_derive_prediction": "dérive des prédictions (≥ 0,1)",
             "une_colonne_en_derive": "au moins une colonne d'entrée en dérive"}
SCORES = ["part_colonnes_derive", "derive_prediction", "derive_duree"] + [f"score_{c}" for c in
                                                                         config.NUMERICAL + config.CATEGORICAL]


def confusion(flag: pd.Series, truth: pd.Series) -> dict:
    tp = int((flag & truth).sum())
    fp = int((flag & ~truth).sum())
    fn = int((~flag & truth).sum())
    return {"semaines_signalees": int(flag.sum()), "vrais_positifs": tp, "faux_positifs": fp, "manques": fn,
            "precision": tp / (tp + fp) if tp + fp else None, "rappel": tp / (tp + fn) if tp + fn else None}


def block_bootstrap_spearman(x: np.ndarray, y: np.ndarray, block: int = 4, n: int = config.N_BOOTSTRAP,
                             seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    starts = np.arange(len(x) - block + 1)
    k = int(np.ceil(len(x) / block))
    stats = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, k)])[: len(x)]
        if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
            continue
        stats.append(spearmanr(x[idx], y[idx]).statistic)
    return float(spearmanr(x, y).statistic), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def did_congestion(days: pd.DataFrame, n: int = config.N_BOOTSTRAP, seed: int = 0) -> dict:
    """Biais = moyenne de (prédiction − durée). Effet du péage = variation du biais dans la zone de péage moins
    variation hors zone, entre mars-décembre 2024 et mars-décembre 2025."""
    d = days.copy()
    d["date"] = pd.to_datetime(d["jour"])
    d = d[d["date"].dt.month >= 3]
    d["annee"] = d["date"].dt.year
    d["courses_hors"] = d["courses"] - d["courses_peage"]
    d["somme_err_hors"] = d["somme_err"] - d["somme_err_peage"]

    def stats(sub: pd.DataFrame) -> dict:
        return {"biais_peage": sub["somme_err_peage"].sum() / sub["courses_peage"].sum(),
                "biais_hors": sub["somme_err_hors"].sum() / sub["courses_hors"].sum(),
                "jours": len(sub), "courses_peage": int(sub["courses_peage"].sum())}

    a, b = d[d["annee"] == 2024], d[d["annee"] == 2025]
    sa, sb = stats(a), stats(b)
    effect = (sb["biais_peage"] - sa["biais_peage"]) - (sb["biais_hors"] - sa["biais_hors"])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n):
        ra = stats(a.iloc[rng.integers(0, len(a), len(a))])
        rb = stats(b.iloc[rng.integers(0, len(b), len(b))])
        boots.append((rb["biais_peage"] - ra["biais_peage"]) - (rb["biais_hors"] - ra["biais_hors"]))
    return {"2024": sa, "2025": sb, "difference_de_differences": effect,
            "ic_bas": float(np.percentile(boots, 2.5)), "ic_haut": float(np.percentile(boots, 97.5))}


def unknown_passengers(months: list[str]) -> dict[str, float]:
    """Part des courses sans `passenger_count`, sur les courses nettoyées (celles que voit le modèle)."""
    return {m: float(data.load_months([m])[0]["passenger_count"].isna().mean()) for m in months}


def run() -> dict:
    weekly = pd.read_csv(config.REPORTS / "hebdo.csv")
    ref = json.loads((config.REPORTS / "reference.json").read_text())
    drift_cols = [c for c in weekly if c.startswith("derive_") and c.removeprefix("derive_") in
                  config.NUMERICAL + config.CATEGORICAL]
    weekly["une_colonne_en_derive"] = weekly[drift_cols].any(axis=1)
    weekly["ratio_mae"] = weekly["mae"] / ref["mae"]
    ctrl, rep = weekly[weekly["phase"] == "controle"], weekly[weekly["phase"] == "rejeu"].reset_index(drop=True)
    truth = rep["alerte_performance"].astype(bool)

    out = {"reference": ref, "semaines_rejeu": len(rep), "semaines_alerte_performance": int(truth.sum()),
           "controle": {"semaines": len(ctrl), "ratio_mae_max": float(ctrl["ratio_mae"].max()),
                        **{f"{s}_max": float(ctrl[s].max()) for s in SCORES}},
           "detecteurs": {}, "correlations": {}}
    for det, label in DETECTORS.items():
        out["detecteurs"][det] = {"description": label, **confusion(rep[det].astype(bool), truth)}
    for s in SCORES:
        rho, lo, hi = block_bootstrap_spearman(rep[s].to_numpy(), rep["ratio_mae"].to_numpy())
        out["correlations"][s] = {"spearman": rho, "ic_bas": lo, "ic_haut": hi}
    out["colonnes_en_derive"] = {c.removeprefix("derive_"): int(rep[c].sum()) for c in drift_cols}
    out["peage_urbain"] = did_congestion(pd.read_csv(config.REPORTS / "jours.csv"))
    months = pd.period_range(config.CHAMPION_MONTHS[0], config.REPLAY_END, freq="M").strftime("%Y-%m")
    out["passagers_inconnus"] = unknown_passengers(list(months))
    (config.REPORTS / "analyse.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out
