"""Historique hebdomadaire du rejeu au format OpenMetrics, pour l'importer dans Prometheus
(`promtool tsdb create-blocks-from openmetrics`) et le voir dans Grafana à côté des métriques en direct.

Chaque valeur est horodatée à la fin de sa semaine, quand elle aurait été connue. Les panneaux Grafana
utilisent last_over_time(...[7d]) pour tracer ces points hebdomadaires en escalier.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config


def _ts(week: str) -> int:
    return int((pd.Timestamp(week) + pd.Timedelta(days=7)).timestamp())


def write(dest: Path) -> dict:
    weekly = pd.read_csv(config.REPORTS / "hebdo.csv")
    ref = json.loads((config.REPORTS / "reference.json").read_text())
    families: dict[str, tuple[str, list[str]]] = {}

    def add(name: str, help_: str, labels: str, week: str, value: float) -> None:
        families.setdefault(name, (help_, []))[1].append(f"{name}{labels} {value:.6g} {_ts(week)}")

    for r in weekly.itertuples():
        lab = f'{{phase="{r.phase}"}}'
        add("taxi_hebdo_mae_minutes", "MAE hebdomadaire du champion", lab, r.semaine, r.mae)
        add("taxi_hebdo_seuil_mae_minutes", "Seuil d'alerte de performance", "", r.semaine,
            ref["seuil_alerte_performance"])
        add("taxi_hebdo_biais_minutes", "Biais hebdomadaire (prédiction - réel)", '{perimetre="tout"}', r.semaine,
            r.biais)
        add("taxi_hebdo_biais_minutes", "Biais hebdomadaire (prédiction - réel)", '{perimetre="peage"}', r.semaine,
            r.biais_peage)
        add("taxi_hebdo_part_colonnes_derive", "Part des colonnes d'entrée en dérive (Evidently)", "", r.semaine,
            r.part_colonnes_derive)
        add("taxi_hebdo_derive_prediction", "Dérive des prédictions (Wasserstein normalisée)", "", r.semaine,
            r.derive_prediction)
        for col in config.NUMERICAL + config.CATEGORICAL:
            add("taxi_hebdo_score_derive", "Score de dérive par colonne (Evidently)", f'{{colonne="{col}"}}',
                r.semaine, getattr(r, f"score_{col}"))
    pol = config.REPORTS / "politiques_hebdo.csv"
    if pol.exists():
        for r in pd.read_csv(pol).itertuples():
            add("taxi_hebdo_mae_politique_minutes", "MAE hebdomadaire par politique de réentraînement",
                f'{{politique="{r.politique}"}}', r.semaine, r.mae)
    lines = []
    for name, (help_, samples) in families.items():
        lines += [f"# HELP {name} {help_}", f"# TYPE {name} gauge"]
        # échantillons d'une même série dans l'ordre chronologique, séries regroupées par famille
        lines += sorted(samples, key=lambda s: (s.split(" ")[0], int(s.rsplit(" ", 1)[1])))
    lines.append("# EOF")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")
    return {"fichier": str(dest), "familles": len(families), "echantillons": len(lines) - 2 * len(families) - 1}
