"""Porte de promotion de la plateforme : le candidat remplace-t-il le champion sur les courses de production ?

Contrôles (seuils dans config.GATE et, pour le comportement, dans la porte v2 du projet 20) :
1. bornes : prédictions finies, entre 1 et 120 min ;
2. performance : le candidat fait mieux que le champion (borne haute de l'IC de la différence de MAE < 0,
   bootstrap apparié par heure) et mieux que la référence sans apprentissage de sa fenêtre ;
3. tranches : aucun arrondissement de départ dégradé de plus de 10 % ;
4. comportement, schéma et latence : mêmes contrôles que le projet 20.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from model_ci import gate as ci_gate
from taxi_eta import baselines, data, evaluate, features

from . import config, registry


def _predict(model, req: pd.DataFrame) -> np.ndarray:
    return model.predict(req)["duree_min"].to_numpy(dtype=float)


def requests(df: pd.DataFrame) -> pd.DataFrame:
    return df[features.REQUEST_COLUMNS].astype({"PULocationID": "int64", "DOLocationID": "int64",
                                                 "passenger_count": "float64"}).reset_index(drop=True)


def evaluate_candidate(eval_df: pd.DataFrame, candidate: int, champion: int | None, train_df: pd.DataFrame) -> dict:
    g = config.GATE
    y = eval_df["duration_min"].to_numpy(dtype=float)
    req = requests(eval_df)
    blocks = pd.to_datetime(eval_df["pickup_datetime"]).dt.strftime("%Y-%m-%d %H").to_numpy()
    zones = data.zone_table(str(config.CACHE))
    frequent = eval_df["PULocationID"].value_counts().index[:60].tolist()
    cand = registry.load_pyfunc(candidate)
    p_cand = _predict(cand, req)
    err_cand = np.abs(p_cand - y)
    report = {"candidat": candidate, "champion": champion, "courses": len(eval_df),
              "periode": [str(eval_df["pickup_datetime"].min()), str(eval_df["pickup_datetime"].max())],
              "mae_candidat": float(err_cand.mean()), "controles": []}
    checks = report["controles"]
    finite = np.isfinite(p_cand)
    checks.append(ci_gate._ok("prédictions finies et entre 1 et 120 min", float(np.mean(finite)), "= 1",
                              bool(finite.all() and p_cand.min() >= 1 and p_cand.max() <= 120), "bornes"))

    champ = None
    if champion is not None and champion != candidate:
        champ = registry.load_pyfunc(champion)
        p_champ = _predict(champ, req)
        err_champ = np.abs(p_champ - y)
        if "prediction_min" in eval_df:                 # ce que le champion a réellement servi
            report["mae_champion_servie"] = float(np.abs(eval_df["prediction_min"].to_numpy(float) - y).mean())
        cmp = evaluate.paired_bootstrap(err_cand, err_champ, blocks, n_boot=g["n_bootstrap"])
        report["mae_champion"] = float(err_champ.mean())
        report["comparaison_champion"] = cmp
        limit, label = (0.0, "< 0 min") if g["superiorite"] else (0.05, "<= 0,05 min")
        ok = cmp["ic_haut"] < limit if g["superiorite"] else cmp["ic_haut"] <= limit
        checks.append(ci_gate._ok("fait mieux que le champion : borne haute de l'IC de (MAE candidat − MAE "
                                  "champion)", cmp["ic_haut"], label, ok, "performance"))
        borough = zones["borough"].reindex(eval_df["PULocationID"].to_numpy()).to_numpy()
        worst, slices = -np.inf, {}
        for b in np.unique(borough):
            m = borough == b
            if m.sum() < g["tranche_min_courses"]:
                continue
            ratio = err_cand[m].mean() / err_champ[m].mean() - 1
            slices[str(b)] = {"courses": int(m.sum()), "mae_candidat": float(err_cand[m].mean()),
                              "mae_champion": float(err_champ[m].mean()), "variation": float(ratio)}
            worst = max(worst, ratio)
        report["tranches"] = slices
        checks.append(ci_gate._ok("pire variation de MAE par arrondissement de départ", worst,
                                  f"<= +{g['degradation_tranche_max']:.0%}", worst <= g["degradation_tranche_max"],
                                  "tranches"))

    ref = baselines.PairMedian(by_period=True).fit(train_df, train_df["duration_min"].to_numpy())
    err_ref = np.abs(ref.predict(eval_df) - y)
    cmp_ref = evaluate.paired_bootstrap(err_cand, err_ref, blocks, n_boot=g["n_bootstrap"])
    report["mae_reference"] = float(err_ref.mean())
    report["comparaison_reference"] = cmp_ref
    checks.append(ci_gate._ok("bat la référence (médiane par trajet et tranche horaire de la fenêtre)",
                              cmp_ref["ic_haut"], "< 0 min", cmp_ref["ic_haut"] < 0, "performance"))

    cand_b = ci_gate.behavior_metrics(cand, zones, frequent)
    champ_b = ci_gate.behavior_metrics(champ, zones, frequent) if champ is not None else None
    report["comportement"] = {"candidat": cand_b, "champion": champ_b}
    checks += ci_gate.behavioral(cand_b, champ_b)
    checks += ci_gate.schema_checks(cand, zones, frequent)
    p95 = ci_gate.latency_ms(cand, req)
    checks.append(ci_gate._ok("latence p95 d'une requête unitaire (ms)", p95,
                              f"<= {ci_gate.config.GATE['latence_p95_ms_max']}",
                              p95 <= ci_gate.config.GATE["latence_p95_ms_max"], "latence"))
    report["ok"] = all(c["ok"] for c in checks)
    report["refus"] = [c["controle"] for c in checks if not c["ok"]]
    return report
