import json

import numpy as np

from recsys import config, content, experiment


def test_select_then_final_on_the_synthetic_market(market, monkeypatch):
    monkeypatch.setattr(config, "RECENT_DAYS", [30])
    monkeypatch.setattr(config, "KNN_NEIGHBORS", [10])
    monkeypatch.setattr(config, "EASE_LAMBDA", [10.0])
    monkeypatch.setattr(config, "HALF_LIVES", [5.0])
    monkeypatch.setattr(config, "ALPHAS", [0.5])
    monkeypatch.setattr(config, "BETAS", [0.25])
    monkeypatch.setattr(config, "N_BOOTSTRAP", 50)
    monkeypatch.setattr(content, "embeddings",
                        lambda items: np.array([[1.0, 0.0] if int(i[1:]) < 30 else [0.0, 1.0] for i in items],
                                               dtype=np.float32))
    v = experiment.select(log=lambda s: None)
    assert set(v["choix"]) == {"popularite", "itemknn", "ease", "contenu", "hybride", "tendance"}
    t = experiment.final(log=lambda s: None)
    assert t["modeles"]["ease"]["connus"]["ndcg"] > t["modeles"]["popularite"]["connus"]["ndcg"]
    assert json.loads((config.REPORTS / "test.json").read_text())["modeles"]["hybride"]["configuration"].startswith(
        "hybride")
    assert t["modeles"]["tendance"]["configuration"] == "hybride + popularité récente (β = 0.25)"
    groups = t["par_historique"]
    assert sum(g["utilisateurs"] for g in groups) == t["cibles"]["utilisateurs_evalues"]
    assert all(set(g["ndcg"]) == set(t["modeles"]) for g in groups if g["utilisateurs"])
    from recsys import figures
    figures.main()
    assert {f.name for f in (config.REPORTS / "figures").iterdir()} == {"resultats_test.png", "par_historique.png"}


def test_service_recommends_unseen_games_and_handles_unknown_players(market, monkeypatch):
    from fastapi.testclient import TestClient

    from recsys import service
    test_select_then_final_on_the_synthetic_market(market, monkeypatch)
    monkeypatch.setattr(content, "metadata", lambda items: __import__("pandas").DataFrame(
        {"item_id": sorted(items), "titre": [f"Jeu {i}" for i in sorted(items)]}))
    d = experiment.export(log=lambda s: None)
    client = TestClient(service.create_app(d))
    r = client.get("/recommandations/U0?k=5").json()
    assert r["strategie"].startswith("hybride") and len(r["jeux"]) == 5
    r2 = client.get("/recommandations/inconnu").json()
    assert r2["strategie"].startswith("popularité") and len(r2["jeux"]) == 10
    assert client.get("/semblables/I3?k=3").json()["semblables"][0]["item_id"] != "I3"
    assert client.get("/semblables/zzz").status_code == 404
