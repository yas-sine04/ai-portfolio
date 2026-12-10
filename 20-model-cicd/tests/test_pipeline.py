"""Chaîne complète sur la ville miniature : bootstrap, candidat, porte, promotion, refus d'un candidat fautif."""
import json

import pytest

from model_ci import cli, config, training


def run(*argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(list(argv))
    return exc.value.code


def test_healthy_candidate_is_promoted_and_faulty_one_is_refused(ci):
    assert run("bootstrap") == 0
    assert training.alias_version("champion") == 1
    assert run("bootstrap") == 0                           # idempotent : un champion existe déjà
    assert training.alias_version("champion") == 1

    assert run("train", "--mois", "2024-02,2024-03") == 0
    assert run("gate") == 0
    gate = json.loads((config.OUT / "porte.json").read_text())
    assert gate["ok"] and gate["candidat"] == 2 and gate["champion"] == 1
    families = {c["famille"] for c in gate["controles"]}
    assert {"performance", "tranches", "comportement", "schéma", "latence", "bornes"} <= families
    assert (config.OUT / "porte.md").read_text().startswith("### Porte de promotion : ✅")

    assert run("promote") == 0
    assert training.alias_version("champion") == 2
    assert training.alias_version("ancien-champion") == 1

    # bug de fuseau horaire à l'entraînement : la porte doit le refuser, la promotion aussi
    assert run("train", "--mois", "2024-02,2024-03", "--faute", "fuseau-horaire") == 0
    assert run("gate") == 1
    gate = json.loads((config.OUT / "porte.json").read_text())
    failed = {c["controle"] for c in gate["controles"] if not c["ok"]}
    assert "trajets plus longs à 17 h 30 qu'à 4 h (mardi)" in failed
    assert run("promote") == 1
    assert training.alias_version("champion") == 2      # le champion n'a pas bougé


def test_promote_refuses_if_candidate_changed_after_gate(ci):
    assert run("bootstrap") == 0
    assert run("train", "--mois", "2024-02,2024-03") == 0
    assert run("gate") == 0
    assert run("train", "--mois", "2024-02,2024-03", "--graine", "1") == 0   # nouveau candidat non évalué
    assert run("promote") == 1
    assert training.alias_version("champion") == 1


def test_validate_data_command(ci, raw):
    assert run("validate-data", "--mois", "2024-03") == 0
    assert (config.OUT / "donnees-2024-03.md").exists()


def test_manual_rollback_with_alias(ci):
    assert run("bootstrap") == 0
    assert run("train", "--mois", "2024-02,2024-03") == 0
    assert run("gate") == 0 and run("promote") == 0
    assert training.alias_version("champion") == 2
    assert run("alias", "--nom", "champion", "--version", "1") == 0     # retour arrière en une commande
    assert training.alias_version("champion") == 1
