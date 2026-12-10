"""Relevé de la démonstration et figure, sur des réponses Prometheus et contrôleur simulées."""
import json

import httpx
import pandas as pd

from mlplatform import config, figures, timeline


def test_timeline_and_figure_from_recorded_series(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    t = pd.date_range("2026-01-01 10:00", periods=60, freq="1min", tz="UTC")
    mae = [3.4] * 20 + [5.2] * 25 + [3.9] * 15
    values = {"mae": mae, "biais": [0.0] * 60, "version": [1] * 40 + [2] * 20,
              "pipeline": [0] * 32 + [1] * 8 + [0] * 20, "requetes_s": [40] * 60, "latence_p95_s": [0.02] * 60,
              "alerte_attente": [0] * 22 + [1] * 10 + [0] * 28, "alerte_active": [0] * 32 + [1] * 18 + [0] * 10}
    exprs = {e: k for k, e in timeline.SERIES.items()}

    def fake_get(url, params=None, timeout=None):
        if url.endswith("/executions"):
            return httpx.Response(200, json={"executions": [{"decision": "promu", "candidat": 2}], "journal": []},
                                  request=httpx.Request("GET", url))
        v = values[exprs[params["query"]]]
        body = {"data": {"result": [{"values": [[x.timestamp(), str(y)] for x, y in zip(t, v, strict=True)]}]}}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(timeline.httpx, "get", fake_get)
    out = timeline.collect(t[0].isoformat(), t[-1].isoformat(), [("semaine du 2024-12-09", t[20].isoformat())])
    assert out["alerte_active"] == t[32].isoformat()
    assert out["changements_de_version"] == [{"horodatage": t[40].isoformat(), "version": 2}]
    assert json.loads((tmp_path / "demo.json").read_text())["versions_servies"] == [1, 2]
    figures.main()
    assert (tmp_path / "figures" / "chronologie.png").stat().st_size > 10_000
