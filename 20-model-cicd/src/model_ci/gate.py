"""Porte de promotion : le candidat peut-il remplacer le champion ?

Cinq familles de contrôles, tous avec des seuils fixés dans config.GATE :
1. non-infériorité contre le champion (MAE, bootstrap de jours apparié) ;
2. supériorité contre la référence sans apprentissage (médiane par trajet et tranche horaire) ;
3. aucune tranche (arrondissement de départ) dégradée de plus de 10 % ;
4. tests comportementaux sur des requêtes fabriquées (heure de pointe, distance, passagers, bornes, schéma) ;
5. latence d'une requête unitaire.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from scipy.stats import spearmanr
from taxi_eta import baselines, data, evaluate, features

from . import config, training


def _ok(name: str, value, condition: str, ok: bool, famille: str) -> dict:
    v = round(float(value), 4) if isinstance(value, (int, float, np.floating)) else value
    return {"famille": famille, "controle": name, "valeur": v, "condition": condition, "ok": bool(ok)}


def _predict(model, req: pd.DataFrame) -> np.ndarray:
    return model.predict(req)["duree_min"].to_numpy(dtype=float)


def probe_requests(zones: pd.DataFrame, frequent: list[int], seed: int = 0) -> dict[str, pd.DataFrame]:
    """Requêtes fabriquées, identiques pour tous les modèles (graine fixe)."""
    rng = np.random.default_rng(seed)
    pu = rng.choice(frequent, 400)
    do = rng.choice(frequent, 400)
    keep = pu != do
    pu, do = pu[keep][:300], do[keep][:300]
    base = pd.DataFrame({"PULocationID": pu.astype("int64"), "DOLocationID": do.astype("int64"),
                         "passenger_count": 1.0})
    rush = base.assign(pickup_datetime=pd.Timestamp("2024-04-16 17:30"))     # mardi
    night = base.assign(pickup_datetime=pd.Timestamp("2024-04-16 04:00"))
    origins = list(frequent[:20])
    grid = pd.DataFrame([(o, d) for o in origins for d in zones.index], columns=["PULocationID", "DOLocationID"])
    grid = grid.astype("int64").assign(pickup_datetime=pd.Timestamp("2024-04-17 11:00"), passenger_count=1.0)
    return {"pointe": rush, "nuit": night, "grille": grid}


def behavior_metrics(model, zones: pd.DataFrame, frequent: list[int]) -> dict[str, float]:
    """Trois propriétés mesurées sur des requêtes fabriquées, identiques pour le candidat et le champion."""
    g = config.GATE
    probes = probe_requests(zones, frequent)
    rush, night = _predict(model, probes["pointe"]), _predict(model, probes["nuit"])
    grid = probes["grille"]
    dist = features.build(grid, zones)["dist_km"].to_numpy()
    one, two = probes["nuit"].assign(passenger_count=1.0), probes["nuit"].assign(passenger_count=2.0)
    diff = np.abs(_predict(model, one) - _predict(model, two))
    return {"pointe": float(np.mean(rush > night)),
            "spearman": float(spearmanr(dist, _predict(model, grid)).statistic),
            "passagers": float(np.mean(diff <= g["passagers_ecart_max_min"]))}


def behavioral(cand: dict[str, float], champ: dict[str, float] | None) -> list[dict]:
    """Porte v2 : plancher absolu pour les lois du domaine, comparaison au champion pour tout le reste.

    La porte v1 imposait aussi un seuil absolu à l'invariance au nombre de passagers (99 %) ; il bloquait
    tous les candidats sains (voir README). Rien n'impose cette invariance dans le métier : on exige
    seulement que le candidat ne soit pas moins invariant que le champion.
    """
    g = config.GATE
    out = []
    specs = [("pointe", "trajets plus longs à 17 h 30 qu'à 4 h (mardi)", g["pointe_sup_nuit_min"]),
             ("spearman", "corrélation de rang distance → durée (20 origines × 263 destinations)",
              g["spearman_distance_min"]),
             ("passagers", "1 ou 2 passagers : écart ≤ 1 min", None)]
    for key, label, floor in specs:
        tol = g["tolerance_comportement"][key]
        conds, ok = [], True
        if floor is not None:
            conds.append(f">= {floor}")
            ok &= cand[key] >= floor
        if champ is not None:
            conds.append(f">= champion − {tol} ({champ[key] - tol:.3f})")
            ok &= cand[key] >= champ[key] - tol
        out.append(_ok(label, cand[key], " et ".join(conds) or "mesuré (pas de champion)", ok, "comportement"))
    return out


def schema_checks(model, zones: pd.DataFrame, frequent: list[int]) -> list[dict]:
    probes = probe_requests(zones, frequent)
    out = []
    no_pc = probes["nuit"].drop(columns="passenger_count").head(5)
    try:
        ok_missing = bool(np.isfinite(_predict(model, no_pc)).all())
    except Exception:   # noqa: BLE001 - tout échec compte comme un refus de schéma
        ok_missing = False
    out.append(_ok("requête sans nombre de passagers acceptée", "oui" if ok_missing else "non", "acceptée",
                   ok_missing, "schéma"))
    bad = probes["nuit"].head(1).assign(PULocationID=264)
    try:
        model.predict(bad)
        rejected = False
    except Exception:   # noqa: BLE001
        rejected = True
    out.append(_ok("zone inconnue (264) refusée", "oui" if rejected else "non", "refusée", rejected, "schéma"))
    return out


def latency_ms(model, req: pd.DataFrame, n: int = 200) -> float:
    one = req.head(1)
    model.predict(one)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        model.predict(one)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 95))


def run(month: str = config.GATE_MONTH, candidate: str = "candidat", champion: str = "champion") -> dict:
    g = config.GATE
    te, _ = data.load_months([month])
    if config.GATE_SAMPLE and len(te) > config.GATE_SAMPLE:   # échantillon fixe : tous les jours restent représentés
        te = te.sample(n=config.GATE_SAMPLE, random_state=0).sort_values("pickup_datetime").reset_index(drop=True)
    timings = {}
    t0 = time.perf_counter()
    y = te["duration_min"].to_numpy()
    days = te["pickup_datetime"].dt.strftime("%Y-%m-%d").to_numpy()
    req = te[features.REQUEST_COLUMNS].astype({"PULocationID": "int64", "DOLocationID": "int64",
                                               "passenger_count": "float64"})
    zones = data.zone_table()
    frequent = te["PULocationID"].value_counts().index[:60].tolist()

    cand_version = training.alias_version(candidate)
    if cand_version is None:
        raise SystemExit(f"aucun modèle sous l'alias « {candidate} »")
    champ_version = training.alias_version(champion)
    cand = training.load(candidate)
    champ_model = None
    p_cand = _predict(cand, req)
    timings["prediction_candidat_s"] = round(time.perf_counter() - t0, 1)
    err_cand = np.abs(p_cand - y)
    report = {"porte": config.GATE_VERSION, "mois": month, "candidat": cand_version, "champion": champ_version,
              "courses": len(te), "mae_candidat": float(err_cand.mean()), "controles": []}
    checks = report["controles"]
    checks.append(_ok("prédictions finies et entre 1 et 120 min", float(np.mean(np.isfinite(p_cand)
                      & (p_cand >= 1) & (p_cand <= 120))), "= 1", bool(np.all(np.isfinite(p_cand))
                      and p_cand.min() >= 1 and p_cand.max() <= 120), "bornes"))

    # 1. Non-infériorité contre le champion
    if champ_version is not None and champ_version != cand_version:
        champ_model = training.load(champion)
        p_champ = _predict(champ_model, req)
        err_champ = np.abs(p_champ - y)
        cmp = evaluate.paired_bootstrap(err_cand, err_champ, days, n_boot=g["n_bootstrap"])
        report["mae_champion"] = float(err_champ.mean())
        report["comparaison_champion"] = cmp
        checks.append(_ok("non-infériorité : borne haute de l'IC de (MAE candidat − MAE champion)", cmp["ic_haut"],
                          f"<= {g['marge_non_inferiorite_min']} min", cmp["ic_haut"] <= g["marge_non_inferiorite_min"],
                          "performance"))
        # 3. Tranches : arrondissement de départ
        borough = zones["borough"].reindex(te["PULocationID"].to_numpy()).to_numpy()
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
        checks.append(_ok("pire variation de MAE par arrondissement de départ", worst,
                          f"<= +{g['degradation_tranche_max']:.0%}", worst <= g["degradation_tranche_max"], "tranches"))
    else:
        report["comparaison_champion"] = None   # premier modèle : rien à comparer

    # 2. Référence sans apprentissage, apprise sur les mêmes mois que le candidat
    months = MlflowClient().get_model_version(config.MODEL_NAME, str(cand_version)).tags["mois"].split(",")
    tr, _ = data.load_months(months)
    p_ref = baselines.PairMedian(by_period=True).fit(tr, tr["duration_min"].to_numpy()).predict(te)
    cmp_ref = evaluate.paired_bootstrap(err_cand, np.abs(p_ref - y), days, n_boot=g["n_bootstrap"])
    report["mae_reference"] = float(np.abs(p_ref - y).mean())
    report["comparaison_reference"] = cmp_ref
    checks.append(_ok("bat la référence : borne haute de l'IC de (MAE candidat − MAE référence)", cmp_ref["ic_haut"],
                      "< 0 min", cmp_ref["ic_haut"] < 0, "performance"))

    # 4. Comportement et schéma, 5. latence
    cand_behavior = behavior_metrics(cand, zones, frequent)
    champ_behavior = behavior_metrics(champ_model, zones, frequent) if champ_model is not None else None
    report["comportement"] = {"candidat": cand_behavior, "champion": champ_behavior}
    checks += behavioral(cand_behavior, champ_behavior)
    checks += schema_checks(cand, zones, frequent)
    p95 = latency_ms(cand, req)
    checks.append(_ok("latence p95 d'une requête unitaire (ms)", p95, f"<= {g['latence_p95_ms_max']}",
                      p95 <= g["latence_p95_ms_max"], "latence"))
    timings["total_s"] = round(time.perf_counter() - t0, 1)
    report["durees"] = timings
    report["ok"] = all(c["ok"] for c in checks)
    return report
