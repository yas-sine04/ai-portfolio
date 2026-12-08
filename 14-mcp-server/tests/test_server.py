"""Tests de protocole : un vrai client MCP parle au serveur (transport en mémoire)."""
import json

import anyio
import pytest
from mcp import Client

from conftest import FakeAPI, make_om
from meteo_mcp.server import create_server


def call(server, name, args):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


def test_lists_tools_with_schemas_and_annotations(fake_api):
    async def go():
        async with Client(create_server(make_om(fake_api))) as c:
            return await c.list_tools(), await c.list_resources(), await c.list_prompts(), c.server_info
    tools, resources, prompts, info = anyio.run(go)
    by_name = {t.name: t for t in tools.tools}
    assert set(by_name) == {"chercher_lieu", "previsions", "historique", "qualite_air"}
    h = by_name["historique"]
    assert h.input_schema["required"] == ["date_debut", "date_fin"]
    assert h.annotations.read_only_hint and not h.annotations.destructive_hint
    assert by_name["previsions"].input_schema["properties"]["jours"]["maximum"] == 16
    assert [str(r.uri) for r in resources.resources] == ["meteo://codes-wmo"]
    assert [p.name for p in prompts.prompts] == ["bulletin"]
    assert info.name == "meteo-open-meteo"


def test_history_tool_returns_summary(fake_api):
    r = call(create_server(make_om(fake_api)), "historique",
             {"lieu": "Lyon", "date_debut": "2026-10-01", "date_fin": "2026-10-03", "inclure_jours": False})
    assert not r.is_error
    data = json.loads(r.content[0].text)
    assert data["lieu"]["nom"] == "Lyon" and "jours" not in data
    assert data["resume"]["temp_max_record_c"] == 12.0 and data["resume"]["date_plus_chaude"] == "2026-10-03"


def test_homonym_warning_reaches_client(fake_api):
    data = json.loads(call(create_server(make_om(fake_api)), "previsions", {"lieu": "Brest", "jours": 1}).content[0].text)
    assert data["lieu"]["pays"] == "Biélorussie" and "Bretagne, France" in data["lieu"]["attention"]
    data = json.loads(call(create_server(make_om(fake_api)), "previsions",
                           {"lieu": "Brest", "pays": "FR", "jours": 1}).content[0].text)
    assert data["lieu"]["pays"] == "France" and "attention" not in data["lieu"]


@pytest.mark.parametrize("name,args,msg", [
    ("historique", {"lieu": "Lyon", "date_debut": "2026-10-05", "date_fin": "2026-10-01"}, "postérieure"),
    ("historique", {"lieu": "Atlantide", "date_debut": "2026-10-01", "date_fin": "2026-10-02"}, "introuvable"),
    ("previsions", {"lieu": "Lyon", "jours": 40}, "less than or equal"),
    ("previsions", {"latitude": 123, "longitude": 0}, "less than or equal"),
    ("chercher_lieu", {}, "nom"),
])
def test_errors_are_reported_not_raised(fake_api, name, args, msg):
    r = call(create_server(make_om(fake_api)), name, args)
    assert r.is_error and msg in r.content[0].text


def test_period_checked_before_any_network_call(fake_api):
    r = call(create_server(make_om(fake_api)), "historique",
             {"lieu": "Lyon", "date_debut": "2026-10-05", "date_fin": "2026-10-01"})
    assert r.is_error and fake_api.requests == []


def test_resource_and_prompt(fake_api):
    async def go():
        async with Client(create_server(make_om(fake_api))) as c:
            return await c.read_resource("meteo://codes-wmo"), await c.get_prompt("bulletin", {"lieu": "Nice"})
    res, prompt = anyio.run(go)
    assert "95 : orage" in res.contents[0].text
    assert "Nice" in prompt.messages[0].content.text


def test_long_history_stays_compact_with_summary_first(fake_api):
    """Régression : 31 jours en JSON indenté dépassaient la troncature du client et le résumé, placé
    après le détail, disparaissait. Le modèle additionnait alors les seuls jours visibles."""
    text = call(create_server(make_om(fake_api)), "historique",
                {"lieu": "Lyon", "date_debut": "2026-10-01", "date_fin": "2026-10-31"}).content[0].text
    assert text.index('"resume"') < text.index('"jours"')
    assert len(text) < 3000
    data = json.loads(text)
    assert len(data["jours"]) == 31 and data["jours"][0] == "2026-10-01 : ciel clair ; 10.0/2.0 °C ; 0.2 mm ; vent 20.0 km/h"
