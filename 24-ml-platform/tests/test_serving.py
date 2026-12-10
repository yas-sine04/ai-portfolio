"""Rechargement à chaud : une version qui ne se charge pas ne remplace jamais celle en service."""
from types import SimpleNamespace

from mlplatform import registry, serving


def test_failed_load_keeps_the_served_version(monkeypatch):
    server = serving.Server(event_store=None, poll_s=3600)
    loads = []

    def load(version):
        loads.append(version)
        if version == 2:
            raise OSError("artefact illisible")
        return SimpleNamespace(version=version, reference=None)

    alias = {"champion": 1}
    monkeypatch.setattr(registry, "alias_version", lambda name: alias.get(name))
    monkeypatch.setattr(registry, "load_booster", load)
    before = serving.RELOADS.labels(resultat="echec")._value.get()
    assert server.refresh() is True and server.model.version == 1
    assert server.refresh() is False and loads == [1]                  # même version : rien à charger
    alias["champion"] = 2
    assert server.refresh() is False and server.model.version == 1     # échec : la v1 reste servie
    assert serving.RELOADS.labels(resultat="echec")._value.get() == before + 1
    alias["champion"] = 3
    assert server.refresh() is True and server.model.version == 3
