import duckdb
import pytest

from agent.client import ChatResult


class ScriptedClient:
    """Faux modèle : renvoie des réponses écrites à l'avance et garde les messages reçus."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def chat(self, messages, tools=None, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        return self.script.pop(0)


def call(name, arguments, id="c1"):
    return {"id": id, "name": name, "arguments": arguments}


def tool_reply(*calls):
    return ChatResult("", list(calls), 10, 5)


def final(text):
    return ChatResult(text, [], 10, 5)


@pytest.fixture
def tiny_db(tmp_path):
    path = tmp_path / "t.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE clients (id INTEGER, Contract VARCHAR, Churn BOOLEAN, MonthlyCharges DOUBLE)")
    con.execute("INSERT INTO clients VALUES (1, 'Month-to-month', true, 70.5), (2, 'Two year', false, 20.25), "
                "(3, 'Month-to-month', false, 99.99)")
    con.close()
    return path
