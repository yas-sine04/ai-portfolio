import httpx
import pytest

from agent.tools.base import ToolError
from agent.tools.wikipedia import WikipediaClient, make_wikipedia_tools, paragraphs_matching

TEXT = ("La ligne 14 est une ligne du métro de Paris, entièrement automatique, longue de plusieurs kilomètres.\n"
        "Inaugurée le 15 octobre 1998, elle relie aujourd'hui Saint-Denis à l'aéroport d'Orly au sud de Paris.\n"
        "Son matériel roulant est composé de rames sur pneumatiques, construites par plusieurs industriels.")


def make_client(tmp_path, statuses=None):
    seen = []
    statuses = list(statuses or [])

    def handler(request):
        seen.append(dict(request.url.params))
        if statuses:
            return httpx.Response(statuses.pop(0), headers={"Retry-After": "0"})
        p = request.url.params
        if p.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [
                {"title": "Ligne 14 du métro de Paris", "snippet": "<span>ligne</span> automatique"}]}})
        if p.get("titles") == "Inexistant":
            return httpx.Response(200, json={"query": {"pages": [{"title": "Inexistant", "missing": True}]}})
        return httpx.Response(200, json={"query": {"pages": [
            {"title": p["titles"], "extract": TEXT, "revisions": [{"revid": 42}]}]}})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return WikipediaClient(cache_dir=tmp_path, http=http), seen


def test_search_strips_html_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.tools.wikipedia.MIN_INTERVAL_S", 0)
    client, seen = make_client(tmp_path)
    assert client.search("ligne 14") == [{"title": "Ligne 14 du métro de Paris", "snippet": "ligne automatique"}]
    client.search("ligne 14")
    assert len(seen) == 1                       # deuxième appel servi par le cache
    offline = WikipediaClient(cache_dir=tmp_path, offline=True)
    assert offline.search("ligne 14")[0]["title"].startswith("Ligne 14")
    with pytest.raises(ToolError):
        offline.search("autre chose")


def test_retry_on_429(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.tools.wikipedia.MIN_INTERVAL_S", 0)
    client, seen = make_client(tmp_path, statuses=[429, 503])
    assert client.page("X")["revid"] == 42
    assert len(seen) == 3


def test_read_tool_passages_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.tools.wikipedia.MIN_INTERVAL_S", 0)
    client, _ = make_client(tmp_path)
    _, lire = make_wikipedia_tools(client)
    out, ok = lire.run('{"titre": "Ligne 14 du métro de Paris", "recherche": "date inauguration"}')
    assert ok and "(révision 42)" in out and "15 octobre 1998" in out and "pneumatiques" not in out
    out, ok = lire.run('{"titre": "Inexistant"}')
    assert not ok and "wikipedia_recherche" in out


def test_paragraphs_matching_ignores_accents():
    assert paragraphs_matching(TEXT, "INAUGURATION") == [TEXT.splitlines()[1]]
    assert paragraphs_matching(TEXT, "zzz") == []
