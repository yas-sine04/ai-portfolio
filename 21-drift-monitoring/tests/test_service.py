import json
import shutil

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from taxi_eta import data, features

from drift_monitor import drift, model, service, windows


def _model_dir(tmp):
    train = windows.month("2024-01")
    m = model.fit(train)
    d = tmp / "model"
    d.mkdir()
    m.booster.save_model(str(d / "model.txt"))
    (d / "meta.json").write_text(json.dumps({"features": m.columns, "log_target": m.log_target, "min_minutes": 1,
                                             "max_minutes": 120}))
    data.zone_table().to_csv(d / "zones.csv")
    ref = windows.month("2024-03")
    frame = drift.monitoring_frame(ref, m.predict(ref))
    (d / "reference.json").write_text(json.dumps(service.reference_histograms(frame, "test v1")))
    return d, m


def test_predict_feedback_and_metrics(city, monkeypatch):
    monkeypatch.setattr(service, "MIN_DRIFT", 500)
    d, m = _model_dir(city)
    client = TestClient(service.create_app(d))
    trips = windows.month("2024-04").head(600)
    body = {"courses": [{"pickup_datetime": t.pickup_datetime.isoformat(), "PULocationID": int(t.PULocationID),
                         "DOLocationID": int(t.DOLocationID), "passenger_count": None} for t in trips.itertuples()]}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    out = r.json()
    expected = m.predict(trips.assign(passenger_count=float("nan")))
    # même modèle, mêmes variables que le prédicteur du rejeu
    assert abs(pd.Series(out["duree_min"]) - pd.Series(expected).round(2)).max() < 0.011
    fb = {"retours": [{"id": i, "duree_reelle_min": float(y)} for i, y in zip(out["ids"], trips["duration_min"],
                                                                                 strict=True)]}
    assert client.post("/retour", json=fb).json()["pris_en_compte"] == 600
    assert client.post("/retour", json=fb).json()["pris_en_compte"] == 0          # un retour ne compte qu'une fois
    metrics = client.get("/metrics/").text
    mae = float(next(line.split()[-1] for line in metrics.splitlines() if line.startswith("taxi_mae_glissante")))
    # le service calcule l'erreur sur la prédiction non arrondie ; la réponse est arrondie au centième
    assert abs(mae - abs(pd.Series(out["duree_min"]) - trips["duration_min"].to_numpy()).mean()) < 0.005
    assert 'taxi_derive_psi{colonne="heure"}' in metrics
    assert 'taxi_modele_info{modele="test v1"} 1.0' in metrics


def test_unknown_zone_is_rejected(city):
    d, _ = _model_dir(city)
    client = TestClient(service.create_app(d))
    r = client.post("/predict", json={"courses": [{"pickup_datetime": "2024-04-02T08:00:00", "PULocationID": 264,
                                                   "DOLocationID": 1}]})
    assert r.status_code == 422
    shutil.rmtree(d)


def test_passenger_psi_waits_for_a_full_window_then_sees_missing_counts(city):
    d, _ = _model_dir(city)
    monitor = service.Monitor(json.loads((d / "reference.json").read_text()))
    trips = windows.month("2024-04").head(2500).assign(passenger_count=float("nan"))   # aucun nombre de passagers
    X = features.build(trips, data.zone_table())
    psi = lambda: REGISTRY.get_sample_value("taxi_derive_psi", {"colonne": "passagers"})  # noqa: E731
    service.PSI.labels(colonne="passagers").set(-1.0)
    monitor.record_inputs(X.iloc[:1000])
    assert psi() == -1.0                                   # fenêtre de 1 000 < 2 000 : rien de publié
    monitor.record_inputs(X.iloc[1000:])
    assert psi() > 1.0                                     # la référence n'a aucun « inconnu »
    assert np.isfinite(REGISTRY.get_sample_value("taxi_derive_psi", {"colonne": "zone_depart"}))
