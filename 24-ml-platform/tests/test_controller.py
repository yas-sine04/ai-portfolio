import threading
import time

from fastapi.testclient import TestClient

from mlplatform import config
from mlplatform.controller import Controller, create_app

FIRING = {"alerts": [{"status": "firing", "labels": {"alertname": "TaxiPerformanceDegradee"}}]}


def _wait(ctrl):
    for _ in range(200):
        if ctrl.running is None:
            return
        time.sleep(0.01)


def test_alert_starts_one_run_and_ignores_duplicates_resolved_and_other_alerts():
    gate = threading.Event()
    calls = []

    def run(reason):
        calls.append(reason)
        gate.wait(2)
        return {"decision": "refuse", "mae_candidat": 4.0, "mae_champion": 3.9}

    ctrl = Controller(run, cooldown_s=3600)
    client = TestClient(create_app(ctrl, token="secret", alert_token="am"))
    am = {"Authorization": "Bearer am"}
    assert client.post("/alertes", json=FIRING).status_code == 401
    assert client.post("/alertes", json=FIRING, headers={"Authorization": "Bearer secret"}).status_code == 401
    first = client.post("/alertes", json=FIRING, headers=am).json()["decisions"][0]
    assert first["declenche"] is True
    again = client.post("/alertes", json=FIRING, headers=am).json()["decisions"][0]
    assert again["declenche"] is False and "en cours" in again["raison"]
    gate.set()
    _wait(ctrl)
    later = client.post("/alertes", json=FIRING, headers=am).json()["decisions"][0]
    assert later["declenche"] is False and "carence" in later["raison"]
    other = {"alerts": [{"status": "firing", "labels": {"alertname": "TaxiLatenceElevee"}},
                        {"status": "resolved", "labels": {"alertname": "TaxiPerformanceDegradee"}}]}
    decisions = client.post("/alertes", json=other, headers=am).json()["decisions"]
    assert [d["declenche"] for d in decisions] == [False, False]
    assert calls == [f"alerte:{next(iter(config.TRIGGER_ALERTS))}"]
    assert client.get("/executions").json()["executions"][0]["decision"] == "refuse"


def test_manual_trigger_requires_the_token_and_failures_are_recorded():
    def run(reason):
        raise RuntimeError("registre injoignable")

    ctrl = Controller(run, cooldown_s=0)
    client = TestClient(create_app(ctrl, token="secret"))
    assert client.post("/executions").status_code == 401
    assert client.post("/executions", headers={"Authorization": "Bearer faux"}).status_code == 401
    assert client.post("/executions", headers={"Authorization": "Bearer secret"}).json()["lance"] is True
    _wait(ctrl)
    out = client.get("/executions").json()["executions"][0]
    assert out["decision"] == "echec" and "registre injoignable" in out["erreur"]
    assert TestClient(create_app(Controller(run), token=None)).post(
        "/executions", headers={"Authorization": "Bearer "}).status_code == 401      # sans jeton configuré : fermé
