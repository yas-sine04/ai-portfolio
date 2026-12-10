"""Quatre politiques de réentraînement rejouées sur les mêmes 91 semaines (config.POLICIES).

Chaque politique part du même champion. Un modèle réentraîné sert à partir de la semaine suivante. Les
réentraînements utilisent la recette exacte du champion. La performance est mesurée sur les mêmes
échantillons hebdomadaires que le rejeu. L'alerte de performance garde le seuil métier fixe (110 % de la
MAE de référence). L'alerte de dérive compare chaque semaine à la fenêtre d'entraînement du modèle en
service : la référence est remplacée à chaque réentraînement, comme on le ferait en production.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, drift, model, windows


class Policy:
    def __init__(self, name: str, champion: model.Predictor, ref_frame: pd.DataFrame):
        self.name, self.model, self.ref_frame = name, champion, ref_frame
        self.last_retrain: int | None = None
        self.retrains: list[dict] = []
        self.pending: tuple[pd.Timestamp, pd.Timestamp] | None = None

    def can_trigger(self, i: int) -> bool:
        return self.last_retrain is None or i - self.last_retrain >= config.COOLDOWN_WEEKS


def monthly_window(start: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Les deux mois civils complets qui précèdent le mois de la semaine `start`."""
    first = start.normalize().replace(day=1)
    return first - pd.DateOffset(months=2), first


_CACHE: dict[tuple[str, str], tuple[model.Predictor, pd.DataFrame, float]] = {}


def cache_dir() -> Path:
    """Modèles réentraînés gardés sur disque : une simulation interrompue reprend sans réentraîner."""
    return config.WORK / "politiques"


def save(path: Path, m: model.Predictor, ref_frame: pd.DataFrame, duration_s: float) -> None:
    tmp = path.with_name(path.name + ".partiel")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    m.booster.save_model(str(tmp / "model.txt"))
    ref_frame.to_parquet(tmp / "reference.parquet")
    meta = {"columns": m.columns, "log_target": m.log_target, "label": m.label, "duree_s": duration_s}
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    tmp.rename(path)                                  # visible seulement une fois complet


def load(path: Path) -> tuple[model.Predictor, pd.DataFrame, float]:
    meta = json.loads((path / "meta.json").read_text())
    m = model.Predictor(lgb.Booster(model_file=str(path / "model.txt")), meta["columns"], meta["log_target"],
                        label=meta["label"])
    return m, pd.read_parquet(path / "reference.parquet"), meta["duree_s"]


def retrain(start: pd.Timestamp, end: pd.Timestamp) -> tuple[model.Predictor, pd.DataFrame, float]:
    """Modèle appris sur toutes les courses de [start, end), et sa nouvelle référence de dérive.

    La durée renvoyée est celle du premier entraînement, même quand le modèle vient du cache disque.
    """
    key = (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    if key not in _CACHE:
        path = cache_dir() / f"{key[0]}_{key[1]}"
        if not path.exists():
            t = time.time()
            df = windows.trips_between(start, end)
            m = model.fit(df, seed=0, label=f"{key[0]} → {key[1]}")
            ref = df.sample(n=config.REFERENCE_SAMPLE, random_state=0)
            save(path, m, drift.monitoring_frame(ref, m.predict(ref)), round(time.time() - t, 1))
        _CACHE[key] = load(path)
    return _CACHE[key]


def run(log=print) -> dict:
    champion = model.load_champion()
    ref = windows.reference()
    ref_frame = drift.monitoring_frame(ref, champion.predict(ref))
    threshold = json.loads((config.REPORTS / "reference.json").read_text())["seuil_alerte_performance"]
    policies = {name: Policy(name, champion, ref_frame) for name in config.POLICIES}
    weeks = windows.week_starts(config.REPLAY_START, config.REPLAY_END)
    rows, days = [], []
    for i, start in enumerate(weeks):
        # 1. Réentraînements décidés avant cette semaine
        for p in policies.values():
            window = None
            if p.name == "mensuelle" and i > 0 and start.month != weeks[i - 1].month:
                window = monthly_window(start)
            elif p.pending is not None:
                window = p.pending
            if window is not None:
                p.model, p.ref_frame, dt = retrain(*window)
                p.last_retrain, p.pending = i, None
                p.retrains.append({"semaine": start.strftime("%Y-%m-%d"), "fenetre": [w.strftime("%Y-%m-%d")
                                   for w in window], "duree_s": dt})
                log(f"{p.name:20s} réentraîné avant {start:%Y-%m-%d} sur {window[0]:%Y-%m-%d} → {window[1]:%Y-%m-%d}")
        # 2. Semaine servie par chaque politique
        df = windows.week(start)
        y = df["duration_min"].to_numpy()
        day = df["pickup_datetime"].dt.strftime("%Y-%m-%d").to_numpy()
        for p in policies.values():
            pred = p.model.predict(df)
            err = np.abs(pred - y)
            row = {"politique": p.name, "semaine": start.strftime("%Y-%m-%d"), "mae": float(err.mean()),
                   "biais": float((pred - y).mean()), "modele": p.model.label or "champion"}
            row["alerte_performance"] = row["mae"] >= threshold
            if p.name == "alerte-derive":
                d = drift.measure(p.ref_frame, drift.monitoring_frame(df, pred))
                row["alerte_derive"] = d["alerte_derive"]
            trigger = (p.name == "alerte-performance" and row["alerte_performance"]) or \
                      (p.name == "alerte-derive" and row.get("alerte_derive", False))
            if trigger and p.can_trigger(i + 1):
                end = start + pd.Timedelta(days=7)
                p.pending = (end - pd.Timedelta(weeks=config.RETRAIN_WEEKS), end)
            rows.append(row)
            days.append(pd.DataFrame({"politique": p.name, "jour": day, "abs": err}).groupby(
                ["politique", "jour"]).agg(courses=("abs", "size"), somme_abs=("abs", "sum")).reset_index())
        log(f"{start:%Y-%m-%d} " + " ".join(f"{r['politique']} {r['mae']:.3f}" for r in rows[-len(policies):]))
    weekly = pd.DataFrame(rows)
    weekly.to_csv(config.REPORTS / "politiques_hebdo.csv", index=False)
    per_day = pd.concat(days, ignore_index=True)
    per_day.to_csv(config.REPORTS / "politiques_jours.csv", index=False)
    summary = summarize(per_day, policies)
    (config.REPORTS / "politiques.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def paired_day_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n: int = config.N_BOOTSTRAP, seed: int = 0) -> dict:
    """MAE(a) − MAE(b) sur les mêmes courses, intervalle par rééchantillonnage de jours."""
    m = a.merge(b, on="jour", suffixes=("_a", "_b"))
    rng = np.random.default_rng(seed)
    sa, sb, c = m["somme_abs_a"].to_numpy(), m["somme_abs_b"].to_numpy(), m["courses_a"].to_numpy()
    delta = sa.sum() / c.sum() - sb.sum() / c.sum()
    boots = []
    for _ in range(n):
        idx = rng.integers(0, len(m), len(m))
        boots.append((sa[idx].sum() - sb[idx].sum()) / c[idx].sum())
    return {"delta_mae": float(delta), "ic_bas": float(np.percentile(boots, 2.5)),
            "ic_haut": float(np.percentile(boots, 97.5)), "jours": len(m)}


def summarize(per_day: pd.DataFrame, policies: dict[str, Policy]) -> dict:
    out = {}
    base = per_day[per_day["politique"] == "jamais"]
    monthly = per_day[per_day["politique"] == "mensuelle"]
    for name, p in policies.items():
        d = per_day[per_day["politique"] == name]
        out[name] = {"description": config.POLICIES[name], "mae": float(d["somme_abs"].sum() / d["courses"].sum()),
                     "reentrainements": len(p.retrains), "detail": p.retrains,
                     "contre_jamais": None if name == "jamais" else paired_day_bootstrap(d, base),
                     "contre_mensuelle": None if name == "mensuelle" else paired_day_bootstrap(d, monthly)}
    return out
