"""Règles de la porte v2, sans modèle : planchers du domaine et comparaison au champion."""
from model_ci import config, gate


def _by_label(checks):
    return {c["controle"].split(" ")[0]: c for c in checks}


def test_passenger_invariance_is_relative_to_champion():
    champ = {"pointe": 1.0, "spearman": 0.89, "passagers": 0.97}
    cand = {"pointe": 1.0, "spearman": 0.89, "passagers": 0.965}       # 97 % comme les candidats sains
    checks = gate.behavioral(cand, champ)
    assert all(c["ok"] for c in checks)
    worse = gate.behavioral({**cand, "passagers": 0.90}, champ)          # recul de 7 points : refusé
    assert not _by_label(worse)["1"]["ok"]


def test_domain_floors_hold_even_if_champion_is_bad():
    champ = {"pointe": 0.5, "spearman": 0.3, "passagers": 0.9}           # champion lui-même défaillant
    cand = {"pointe": 0.6, "spearman": 0.5, "passagers": 0.9}
    checks = _by_label(gate.behavioral(cand, champ))
    assert not checks["trajets"]["ok"]       # plancher 0,95 : l'heure de pointe doit rester plus lente
    assert not checks["corrélation"]["ok"]   # plancher 0,80 : la durée doit croître avec la distance


def test_without_champion_only_floors_apply():
    checks = gate.behavioral({"pointe": 0.99, "spearman": 0.85, "passagers": 0.5}, None)
    assert all(c["ok"] for c in checks)
    assert config.GATE_VERSION == "v2"
