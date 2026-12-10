"""Rejeu de la production semaine par semaine : performance du champion et dérive, sans jamais réentraîner."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config, drift, model, windows


def _perf(df: pd.DataFrame, pred: np.ndarray, cbd: set[int]) -> tuple[dict, pd.DataFrame]:
    y = df["duration_min"].to_numpy()
    err = pred - y
    in_cbd = df["PULocationID"].isin(cbd).to_numpy() & df["DOLocationID"].isin(cbd).to_numpy()
    row = {"courses": len(df), "mae": float(np.abs(err).mean()), "biais": float(err.mean()),
           "mediane_duree": float(np.median(y)), "mediane_prediction": float(np.median(pred)),
           "courses_peage": int(in_cbd.sum()), "mae_peage": float(np.abs(err[in_cbd]).mean()),
           "biais_peage": float(err[in_cbd].mean()), "mediane_duree_peage": float(np.median(y[in_cbd]))}
    days = pd.DataFrame({"jour": df["pickup_datetime"].dt.strftime("%Y-%m-%d").to_numpy(), "abs": np.abs(err),
                         "err": err, "peage": in_cbd})
    per_day = days.groupby("jour").agg(courses=("abs", "size"), somme_abs=("abs", "sum"), somme_err=("err", "sum"))
    cbd_day = days[days["peage"]].groupby("jour").agg(courses_peage=("abs", "size"), somme_abs_peage=("abs", "sum"),
                                                       somme_err_peage=("err", "sum"))
    return row, per_day.join(cbd_day).reset_index()


def run(log=print) -> dict:
    champion = model.load_champion()
    cbd = set(windows.cbd_zones())
    ref = windows.reference()
    ref_pred = champion.predict(ref)
    ref_frame = drift.monitoring_frame(ref, ref_pred)
    ref_perf, _ = _perf(ref, ref_pred, cbd)
    threshold = config.ALERTS["performance_ratio"] * ref_perf["mae"]
    reference = {"mois": config.REFERENCE_MONTH, "modele": champion.label, **ref_perf,
                 "seuil_alerte_performance": threshold}
    (config.REPORTS / "reference.json").write_text(json.dumps(reference, indent=1, ensure_ascii=False))
    log(f"référence {config.REFERENCE_MONTH} : MAE {ref_perf['mae']:.3f}, seuil d'alerte {threshold:.3f}")

    weeks = [("controle", w) for w in windows.week_starts(config.CONTROL_START, config.CONTROL_END)]
    weeks += [("rejeu", w) for w in windows.week_starts(config.REPLAY_START, config.REPLAY_END)]
    rows, days = [], []
    for phase, start in weeks:
        t = time.time()
        df = windows.week(start)
        pred = champion.predict(df)
        perf, per_day = _perf(df, pred, cbd)
        d = drift.measure(ref_frame, drift.monitoring_frame(df, pred))
        row = {"semaine": start.strftime("%Y-%m-%d"), "phase": phase, **perf,
               "alerte_performance": perf["mae"] >= threshold, "part_colonnes_derive": d["part_colonnes_derive"],
               "alerte_derive": d["alerte_derive"], "derive_prediction": d["derive_prediction"],
               "alerte_derive_prediction": d["derive_prediction"] >= config.ALERTS["prediction_drift"],
               "derive_duree": d["derive_duree"]}
        for col, v in d["colonnes"].items():
            row[f"score_{col}"] = v["score"]
            row[f"derive_{col}"] = v["derive"]
        rows.append(row)
        days.append(per_day.assign(semaine=row["semaine"]))
        log(f"{row['semaine']} MAE {perf['mae']:.3f} biais {perf['biais']:+.2f} dérive {d['part_colonnes_derive']:.2f} "
            f"préd. {d['derive_prediction']:.3f} ({time.time() - t:.1f} s)")
    weekly = pd.DataFrame(rows)
    weekly.to_csv(config.REPORTS / "hebdo.csv", index=False)
    pd.concat(days, ignore_index=True).to_csv(config.REPORTS / "jours.csv", index=False)
    return {"semaines": len(weekly), "reference": reference}


def evidently_html(week: str) -> str:
    """Rapport Evidently complet d'une semaine, à ouvrir dans un navigateur (non versionné)."""
    champion = model.load_champion()
    ref = windows.reference()
    cur = windows.week(pd.Timestamp(week))
    path = config.WORK / "evidently" / f"derive-{week}.html"
    drift.measure(drift.monitoring_frame(ref, champion.predict(ref)),
                  drift.monitoring_frame(cur, champion.predict(cur)), html=path)
    return str(path)
