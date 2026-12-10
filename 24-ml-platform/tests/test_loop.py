"""La boucle complète, en local : ingestion → champion → trafic servi → réentraînement → porte → rechargement."""
import json
from pathlib import Path

import pandas as pd
import pytest
from conftest import MONTHS, make_source
from fastapi.testclient import TestClient
from model_ci import config as ci_config
from taxi_eta import data

from mlplatform import cli, config, events, ingest, pipeline, registry, serving, storage, training
from mlplatform.storage import Store


def serve(client, start: str, end: str, n: int = 1500) -> int:
    """Courses réelles de la ville miniature envoyées au service, puis leur durée réelle."""
    df, _ = data.load_months(["2024-04"], raw=ingest.SOURCE)
    df = df[(df["pickup_datetime"] >= start) & (df["pickup_datetime"] < end)]
    df = df.sample(n=min(n, len(df)), random_state=0)
    sent = 0
    for s in range(0, len(df), 250):
        chunk = df.iloc[s:s + 250]
        courses = [{"pickup_datetime": r.pickup_datetime.isoformat(), "PULocationID": int(r.PULocationID),
                    "DOLocationID": int(r.DOLocationID), "passenger_count": float(r.passenger_count)}
                   for r in chunk.itertuples()]
        ids = client.post("/predict", json={"courses": courses}).json()["ids"]
        fb = [{"id": i, "duree_reelle_min": float(d)} for i, d in zip(ids, chunk["duration_min"], strict=True)]
        sent += client.post("/retour", json={"retours": fb}).json()["pris_en_compte"]
    return sent


@pytest.fixture()
def running(platform):
    lake = storage.lake()
    report = ingest.run(MONTHS, lake, log=lambda s: None)
    assert [r["destination"] for r in report] == ["brut"] * 4
    boot = pipeline.bootstrap(lake, log=lambda s: None)
    assert boot["decision"] == "promu" and registry.alias_version("champion") == boot["version"]
    ev = storage.events()
    app = serving.create_app(ev, poll_s=3600)
    with TestClient(app) as client:
        assert serve(client, "2024-04-24", "2024-05-01") > 1000
        app.state.server.log.inner.flush()
        yield lake, ev, app, client


def test_alert_loop_promotes_a_better_candidate_then_service_swaps_and_rolls_back(running, capsys):
    lake, ev, app, client = running
    out = pipeline.run(lake, ev, trigger="alerte:TaxiPerformanceDegradee", log=lambda s: None)
    assert out["decision"] == "promu", out["refus"]
    assert out["mae_candidat"] < out["mae_champion"] and out["comparaison"]["ic_haut"] < 0
    assert abs(out["mae_champion_servie"] - out["mae_champion"]) < 0.01     # ce que le service a réellement servi
    # pas de fuite : la fenêtre d'apprentissage s'arrête avant le premier jour évalué
    first_eval = pd.Timestamp(out["periode_evaluee"][0]).normalize()
    assert pd.Timestamp(out["fenetre"][1]) == first_eval
    assert training.window(lake, *out["fenetre"])["pickup_datetime"].max() < first_eval
    new, old = out["candidat"], out["champion_avant"]
    assert registry.alias_version("champion") == new and registry.alias_version("precedent") == old
    assert registry.version_info(new)["tags"]["porte"] == "promu"

    server = app.state.server
    assert server.refresh() is True and client.get("/health").json()["version"] == new
    assert client.post("/predict", json={"courses": [{"pickup_datetime": "2024-04-30T08:00:00", "PULocationID": 2,
                                                      "DOLocationID": 5}]}).json()["version"] == new
    assert pipeline.rollback() == {"champion": old, "retiree": new}
    assert server.refresh() is True and client.get("/health").json()["version"] == old

    capsys.readouterr()
    cli.main(["statut"])                                                  # alias lus dans le registre
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith(f"v{old} champion") for line in lines), lines


def test_gate_refuses_a_worse_candidate_and_keeps_the_champion(running, monkeypatch):
    lake, ev, app, client = running
    champion = registry.alias_version("champion")
    monkeypatch.setattr(ci_config, "NUM_BOOST_ROUND", 1)                 # candidat quasi constant
    monkeypatch.setattr(ci_config, "PARAMS", {**ci_config.PARAMS, "learning_rate": 0.01})
    out = pipeline.run(lake, ev, trigger="manuel", log=lambda s: None)
    assert out["decision"] == "refuse" and any("champion" in r for r in out["refus"])
    assert registry.alias_version("champion") == champion and registry.alias_version("candidat") == out["candidat"]
    assert app.state.server.refresh() is False                          # le service ne bouge pas
    info = registry.version_info(out["candidat"])
    assert info["tags"]["porte"] == "refuse"
    report = registry.client().download_artifacts(info["run_id"], "porte.json")
    assert json.loads(Path(report).read_text())["ok"] is False

    # l'alerte dure et revient : rien n'a changé, donc pas de nouvel entraînement ni de nouvelle version
    again = pipeline.run(lake, ev, trigger="alerte:TaxiPerformanceDegradee", log=lambda s: None)
    assert again["decision"] == "inchange" and again["candidat_refuse"] == out["candidat"]
    assert registry.alias_version("candidat") == out["candidat"]
    versions = registry.client().search_model_versions(f"name='{config.MODEL_NAME}'")
    assert max(int(v.version) for v in versions) == out["candidat"]


def test_not_enough_feedback_means_no_training(platform):
    out = pipeline.run(storage.lake(), storage.events(), log=lambda s: None)
    assert out["decision"] == "abandon" and out["retours"] == 0


def test_ingestion_quarantines_a_month_that_breaks_the_contract(platform, tmp_path, monkeypatch):
    src = make_source(tmp_path / "source2")
    df = pd.read_parquet(src / "yellow_tripdata_2024-02.parquet")
    df.head(1500).to_parquet(src / "yellow_tripdata_2024-02.parquet")       # un quart du volume attendu
    monkeypatch.setattr(ingest, "SOURCE", src)
    lake = Store(f"file://{tmp_path / 'lac2'}")
    out = ingest.run(["2024-01", "2024-02"], lake, log=lambda s: None)
    assert [r["destination"] for r in out] == ["brut", "quarantaine"]
    assert any("volume" in e for e in out[1]["echecs"])
    with pytest.raises(FileNotFoundError, match="quarantaine"):
        ingest.stage(["2024-02"], lake, cache=tmp_path / "cache2")

    # Seul un opérateur la lève, avec un motif tracé dans le rapport du contrôle.
    with pytest.raises(ValueError, match="motif"):
        ingest.release("2024-02", "  ", lake, log=lambda s: None)
    ingest.release("2024-02", "volume vérifié avec la source", lake, log=lambda s: None)
    assert not lake.exists("quarantaine/yellow_tripdata_2024-02.parquet")
    report = json.loads(lake.get_bytes("controles/2024-02.json"))
    assert report["liberation"]["motif"] == "volume vérifié avec la source"
    assert any("volume" in c for c in report["liberation"]["controles_en_echec"])
    assert (ingest.stage(["2024-02"], lake, cache=tmp_path / "cache2") / "yellow_tripdata_2024-02.parquet").exists()
    with pytest.raises(FileNotFoundError, match="pas en quarantaine"):
        ingest.release("2024-02", "deux fois", lake, log=lambda s: None)


def test_event_log_feeds_the_gate_with_served_versions(running):
    _, ev, _, _ = running
    df = events.labelled(ev)
    assert len(df) > 1000 and set(df["version"]) == {registry.alias_version("champion")}
    assert (df["pickup_datetime"] > df["pickup_datetime"].max() - pd.Timedelta(days=7)).all()
