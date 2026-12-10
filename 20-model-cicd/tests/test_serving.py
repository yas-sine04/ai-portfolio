"""L'API de l'image Docker, testée en mémoire puis par le test de fumée sur un vrai serveur HTTP."""
import importlib
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from model_ci import cli


def _export(ci, tmp_path, monkeypatch):
    for argv in (["bootstrap"], ["export", "--alias", "champion", "--dest", str(tmp_path / "model")]):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 0
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "model"))
    from model_ci import serve
    return importlib.reload(serve)


def test_api_predicts_and_rejects_bad_zone(ci, tmp_path, monkeypatch):
    serve = _export(ci, tmp_path, monkeypatch)
    client = TestClient(serve.app)
    health = client.get("/health").json()
    assert health["statut"] == "ok" and health["version"] == 1
    r = client.post("/predict", json={"courses": [
        {"pickup_datetime": "2024-04-16T17:30:00", "PULocationID": 1, "DOLocationID": 6, "passenger_count": 1},
        {"pickup_datetime": "2024-04-16T04:00:00", "PULocationID": 2, "DOLocationID": 2}]})
    assert r.status_code == 200
    long_trip, short_trip = r.json()["duree_min"]
    assert long_trip > short_trip
    assert client.post("/predict", json={"courses": [
        {"pickup_datetime": "2024-04-16T17:30:00", "PULocationID": 999, "DOLocationID": 6}]}).status_code == 422
    assert client.post("/predict", json={"courses": []}).status_code == 422


def test_smoke_command_against_live_server(ci, tmp_path, monkeypatch):
    serve = _export(ci, tmp_path, monkeypatch)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(serve.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        with pytest.raises(SystemExit) as exc:
            cli.main(["smoke", "--url", f"http://127.0.0.1:{port}", "--depart", "1", "--arrivee", "6"])
        report = (ci / "out" / "smoke.json").read_text()
        assert exc.value.code == 0, report
        assert '"GET /health"' in report and "zone 999 refusée proprement" in report
    finally:
        server.should_exit = True
        thread.join(timeout=5)
