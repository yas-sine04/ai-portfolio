"""Pipeline de réentraînement : retours de production → fenêtre d'apprentissage → candidat → porte → promotion.

1. Période évaluée : les courses servies des 7 derniers jours dont la durée réelle est revenue.
2. Fenêtre d'apprentissage : les 8 semaines du lac qui précèdent le premier jour évalué (aucun chevauchement).
3. Le candidat est entraîné, enregistré, puis passé à la porte contre le champion sur la période évaluée.
4. Accepté : il devient « champion », l'ancien devient « precedent » (retour arrière en une commande).
   Refusé : le champion reste ; la version et le rapport restent dans le registre pour l'enquête.
"""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import mlflow
import pandas as pd

from . import config, events, gate, registry, training
from .storage import Store


def training_window(eval_df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.to_datetime(eval_df["pickup_datetime"]).min().normalize()
    return first - pd.Timedelta(weeks=config.RETRAIN_WEEKS), first


def _record(version: int, run_id: str, report: dict, decision: str) -> None:
    c = registry.client()
    c.log_dict(run_id, report, "porte.json")
    for name in ("mae_candidat", "mae_champion", "mae_reference"):
        if report.get(name) is not None:
            c.log_metric(run_id, f"porte_{name}", report[name])
    registry.tag(version, "porte", decision)


def promote(version: int) -> int | None:
    old = registry.alias_version("champion")
    if old is not None and old != version:
        registry.set_alias("precedent", old)
    registry.set_alias("champion", version)
    return old


def rollback() -> dict:
    """Remet la version « precedent » en service (et garde la trace de celle qu'on retire)."""
    prev, cur = registry.alias_version("precedent"), registry.alias_version("champion")
    if prev is None:
        raise SystemExit("aucune version « precedent » : rien à restaurer")
    registry.set_alias("champion", prev)
    registry.set_alias("retiree", cur)
    registry.tag(cur, "retour_arriere", datetime.now(UTC).isoformat(timespec="seconds"))
    return {"champion": prev, "retiree": cur}


def bootstrap(lake: Store, log=print) -> dict:
    """Premier champion (janvier-février 2024), porte sans comparaison : semaine suivante tirée du lac."""
    current = registry.alias_version("champion")
    if current is not None:
        return {"decision": "deja-present", "version": current}
    tr = training.train(lake, config.BOOTSTRAP_START, config.BOOTSTRAP_END, "initialisation", log=log)
    holdout = training.window(lake, *config.BOOTSTRAP_HOLDOUT)
    holdout = holdout.sample(n=min(len(holdout), config.HOLDOUT_SAMPLE), random_state=0)
    report = gate.evaluate_candidate(holdout, tr["version"], None, tr["frame"])
    decision = "promu" if report["ok"] else "refuse"
    _record(tr["version"], tr["run_id"], report, decision)
    if report["ok"]:
        promote(tr["version"])
    log(f"version {tr['version']} : {decision} (MAE {report['mae_candidat']:.3f} sur {config.BOOTSTRAP_HOLDOUT[0]})")
    return {"decision": decision, "version": tr["version"], "mae": report["mae_candidat"], "refus": report["refus"]}


def run(lake: Store, event_store: Store, trigger: str = "manuel", log=print) -> dict:
    t0 = time.time()
    started = datetime.now(UTC).isoformat(timespec="seconds")
    ev = events.labelled(event_store)
    base = {"declencheur": trigger, "debut": started, "retours": len(ev)}
    if len(ev) < config.MIN_EVAL_EVENTS:
        log(f"abandon : {len(ev)} retours, il en faut {config.MIN_EVAL_EVENTS}")
        return {**base, "decision": "abandon", "raison": "pas assez de retours de production"}
    champion = registry.alias_version("champion")
    start, end = training_window(ev)
    log(f"période évaluée : {ev['pickup_datetime'].min()} → {ev['pickup_datetime'].max()} ({len(ev)} courses)")
    tr = training.train(lake, start, end, trigger, log=log)
    registry.set_alias("candidat", tr["version"])
    report = gate.evaluate_candidate(ev, tr["version"], champion, tr["frame"])
    decision = "promu" if report["ok"] else "refuse"
    _record(tr["version"], tr["run_id"], report, decision)
    if report["ok"]:
        promote(tr["version"])
    out = {**base, "decision": decision, "candidat": tr["version"], "champion_avant": champion,
           "fenetre": tr["fenetre"], "periode_evaluee": report["periode"], "mae_candidat": report["mae_candidat"],
           "mae_champion": report.get("mae_champion"), "mae_champion_servie": report.get("mae_champion_servie"),
           "mae_reference": report["mae_reference"], "comparaison": report.get("comparaison_champion"),
           "refus": report["refus"], "duree_entrainement_s": tr["duree_entrainement_s"],
           "duree_s": round(time.time() - t0, 1)}
    with mlflow.start_run(run_name=f"pipeline {trigger}", tags={"type": "pipeline", "decision": decision}):
        mlflow.log_dict(out, "execution.json")
        mlflow.log_metrics({k: v for k, v in out.items() if k.startswith("mae_") and v is not None})
    log(f"version {tr['version']} : {decision} (candidat {out['mae_candidat']:.3f}, champion "
        f"{out['mae_champion'] if out['mae_champion'] is None else round(out['mae_champion'], 3)})")
    return out


def summary_json(out: dict) -> str:
    return json.dumps(out, ensure_ascii=False, indent=1, default=str)
