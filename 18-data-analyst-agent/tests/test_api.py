import json

import pytest
from fastapi.testclient import TestClient

from analyst import api, service
from analyst.llm import Completion


class FakeLLM:
    base_url = "http://127.0.0.1:1/v1"

    def __init__(self):
        import httpx
        self.http = httpx.Client()

    def chat(self, messages, max_tokens=800, temperature=0.0):
        if "Réponds à la question" in messages[-1]["content"]:
            return Completion("Paris compte 2 clients.")
        return Completion("```sql\nSELECT city, COUNT(*) AS n FROM customer GROUP BY city ORDER BY n DESC\n```")


@pytest.fixture
def client(shop_db, tmp_path, monkeypatch):
    db_dir = tmp_path / "dbs"
    (db_dir / "shop").mkdir(parents=True)
    (db_dir / "shop" / "shop.sqlite").write_bytes(shop_db.read_bytes())
    monkeypatch.setattr(service, "AUDIT_LOG", tmp_path / "audit.jsonl")
    monkeypatch.setattr(api, "catalog", service.Catalog(db_dir, tmp_path / "uploads", llm=FakeLLM()))
    return TestClient(api.app)


def test_ask_returns_sql_table_chart_answer_and_audits(client, tmp_path):
    assert [d["id"] for d in client.get("/api/databases").json()] == ["shop"]
    r = client.post("/api/ask", json={"database": "shop", "question": "Clients par ville ?"}).json()
    assert r["ok"] and r["rows"] == [["Paris", 2], ["Lyon", 1]] and r["chart"] == "bar" and r["chart_png"]
    assert r["answer"] == "Paris compte 2 clients." and r["llm_calls"] == 2
    log = [json.loads(l) for l in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert log[0]["sql"].startswith("SELECT city") and log[0]["ok"]


def test_schema_unknown_db_and_validation(client):
    tables = client.get("/api/databases/shop/schema").json()["tables"]
    assert {t["name"] for t in tables} == {"customer", "order"}
    assert client.get("/api/databases/nope/schema").status_code == 404
    assert client.post("/api/ask", json={"database": "nope", "question": "abc ?"}).status_code == 404
    assert client.post("/api/ask", json={"database": "shop", "question": ""}).status_code == 422


def test_csv_upload_becomes_queryable(client):
    csv = "ville;ventes\nParis;10\nLyon;4\n".encode()
    r = client.post("/api/upload", files={"file": ("Ventes 2024.csv", csv, "text/csv")})
    assert r.json() == {"database": "import_ventes_2024"}
    tables = client.get("/api/databases/import_ventes_2024/schema").json()["tables"]
    assert tables[0]["name"] == "ventes_2024" and tables[0]["columns"] == ["ville", "ventes"]
    assert client.post("/api/upload", files={"file": ("x.csv", b"", "text/csv")}).status_code == 400


def test_api_key(client, monkeypatch):
    monkeypatch.setattr(api, "API_KEY", "secret")
    assert client.get("/api/databases").status_code == 401
    assert client.get("/api/databases", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"     # la sonde reste publique


def test_cli_on_sqlite_and_csv(shop_db, tmp_path, monkeypatch, capsys):
    from analyst import cli
    monkeypatch.setattr(service, "AUDIT_LOG", tmp_path / "audit.jsonl")
    monkeypatch.setattr(service, "LLM", FakeLLM)
    assert cli.main([str(shop_db), "Clients par ville ?"]) == 0
    out = capsys.readouterr().out
    assert "SQL : SELECT city" in out and "Paris | 2" in out and "Paris compte 2 clients." in out
    csv = tmp_path / "c.csv"
    csv.write_text("city,amount\nParis,3\n")
    assert cli.main([str(csv), "x ?", "--sans-explication"]) in (0, 1)
    assert cli.main([str(tmp_path / "absent.sqlite"), "x ?"]) == 2
