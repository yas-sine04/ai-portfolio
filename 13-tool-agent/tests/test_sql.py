import pytest

from agent.tools.base import ToolError
from agent.tools.sql import SQLDatabase, check_read_only, make_sql_tools


@pytest.mark.parametrize("q", [
    "SELECT 1", "SELECT count(*) FROM clients WHERE Churn",
    "WITH t AS (SELECT * FROM clients) SELECT avg(MonthlyCharges) FROM t",
    "SELECT 1 UNION SELECT 2",
])
def test_accepts_reads(q):
    check_read_only(q)


@pytest.mark.parametrize("q", [
    "DROP TABLE clients", "DELETE FROM clients", "UPDATE clients SET Churn = false",
    "INSERT INTO clients VALUES (4, 'x', true, 1)", "CREATE TABLE x AS SELECT 1",
    "SELECT 1; DROP TABLE clients", "ATTACH 'autre.db'", "PRAGMA database_list", "COPY clients TO 'x.csv'",
    "SELECT * FROM read_csv('/etc/passwd')", "SELECT * FROM read_text ('/etc/hosts')", "SELEC 1",
    "INSTALL httpfs", "SET threads = 1",
])
def test_rejects_writes_and_files(q):
    with pytest.raises(ToolError):
        check_read_only(q)


def test_database_is_read_only_even_without_guard(tiny_db):
    db = SQLDatabase(tiny_db)
    with pytest.raises(Exception):
        db.con.execute("DELETE FROM clients")
    with pytest.raises(Exception):   # accès aux fichiers externes désactivé
        db.con.execute("SELECT * FROM read_csv('/etc/hostname')")


def test_query_tool_and_schema(tiny_db):
    db = SQLDatabase(tiny_db, {"clients.Churn": "a résilié"})
    schema_tool, query_tool = make_sql_tools(db)
    out, ok = schema_tool.run("{}")
    assert ok and "Table clients (3 lignes)" in out and "a résilié" in out and "'Two year'" in out
    out, ok = query_tool.run('{"requete": "SELECT sum(MonthlyCharges) AS s FROM clients"}')
    assert ok and out.splitlines() == ["s", "190.74"]
    out, ok = query_tool.run('{"requete": "SELECT nope FROM clients"}')
    assert not ok and "DuckDB" in out
    out, ok = query_tool.run('{"requete": "DROP TABLE clients"}')
    assert not ok and "lecture" in out


def test_full_precision_and_row_limit(tiny_db, monkeypatch):
    import agent.tools.sql as sqlmod
    db = SQLDatabase(tiny_db)
    _, query_tool = make_sql_tools(db)
    out, _ = query_tool.run('{"requete": "SELECT 316985.75 * 1.0 AS v"}')
    assert "316985.75" in out   # pas d'arrondi à 6 chiffres
    monkeypatch.setattr(sqlmod, "SQL_MAX_ROWS", 2)
    out, ok = query_tool.run('{"requete": "SELECT * FROM range(10)"}')
    assert ok and "limité à 2 lignes" in out
