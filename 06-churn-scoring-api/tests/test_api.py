import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import Customer

MODELS = Path(__file__).resolve().parents[1] / "models"
RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "telco_churn.csv"
CUSTOMER_FIELDS = [f for f in Customer.model_fields if f not in {"customer_id"}]
EXAMPLE = Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def row_to_payload(row: pd.Series) -> dict:
    d = {k: row[k] for k in CUSTOMER_FIELDS}
    d["senior_citizen"] = row["senior_citizen"] == "Yes"
    d["tenure"] = int(d["tenure"])
    d["monthly_charges"], d["total_charges"] = float(d["monthly_charges"]), float(d["total_charges"])
    return d


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model/info").json()
    assert info["model_name"] == "lightgbm" and 0 < info["threshold"] < 1
    assert info["test_metrics"]["roc_auc"] > 0.8


def test_predict_example_with_reasons(client):
    r = client.post("/predict", json=EXAMPLE, headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "abc123"
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["customer_id"] == EXAMPLE["customer_id"]
    assert body["contact_recommended"] == (body["churn_probability"] >= body["threshold"])
    assert len(body["reasons"]) == 3 and len({x["concept"] for x in body["reasons"]}) == 3


def test_predict_without_explanation(client):
    body = client.post("/predict?explain=false", json=EXAMPLE).json()
    assert body["reasons"] is None


@pytest.mark.parametrize("patch", [
    {"contract": "Three year"},                      # valeur hors catégories
    {"tenure": -1},                                  # borne
    {"monthly_charges": 0},
    {"unexpected_field": 1},                         # champ inconnu interdit
    {"internet_service": "No"},                      # incohérent avec les services internet
    {"phone_service": "Yes"},                        # incohérent avec multiple_lines
])
def test_invalid_inputs_are_rejected(client, patch):
    assert client.post("/predict", json={**EXAMPLE, **patch}).status_code == 422


def test_missing_total_charges_is_imputed(client):
    payload = {k: v for k, v in EXAMPLE.items() if k != "total_charges"}
    assert client.post("/predict", json=payload).status_code == 200


def test_batch(client):
    other = {**EXAMPLE, "customer_id": "B", "contract": "Two year", "tenure": 70}
    r = client.post("/predict/batch", json={"customers": [EXAMPLE, other]})
    body = r.json()
    assert r.status_code == 200 and len(body["predictions"]) == 2
    assert body["predictions"][0]["churn_probability"] > body["predictions"][1]["churn_probability"]
    assert body["n_contact_recommended"] == sum(p["contact_recommended"] for p in body["predictions"])
    assert client.post("/predict/batch", json={"customers": [EXAMPLE] * 1001}).status_code == 422


def test_api_matches_offline_model(client):
    """Non-régression : l'API doit renvoyer exactement les probabilités du pipeline offline."""
    import joblib
    ref = pd.read_parquet(MODELS / "reference_sample.parquet")
    bundle = joblib.load(MODELS / "churn_model.joblib")
    expected = bundle["pipeline"].predict_proba(ref[bundle["features"]])[:, 1]
    payload = {"customers": [row_to_payload(r) for _, r in ref.iterrows()]}
    got = np.array([p["churn_probability"] for p in client.post("/predict/batch", json=payload).json()["predictions"]])
    assert np.allclose(got, expected, atol=1e-4)


@pytest.mark.skipif(not RAW.exists(), reason="données brutes absentes")
def test_schema_accepts_every_real_customer():
    from churn.data import clean
    df = clean(pd.read_csv(RAW))
    for _, row in df.iterrows():
        Customer(**row_to_payload(row))


def test_metrics_and_prediction_log(client, tmp_path, monkeypatch):
    log = tmp_path / "preds.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    client.post("/predict", json=EXAMPLE)
    entry = json.loads(log.read_text().splitlines()[-1])
    assert set(entry) >= {"ts", "churn_probability", "model_version"}
    text = client.get("/metrics").text
    assert 'churn_api_requests_total{path="/predict",status="200"}' in text
    assert "churn_api_churn_probability_bucket" in text


def test_demo_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Score de risque de churn" in r.text
