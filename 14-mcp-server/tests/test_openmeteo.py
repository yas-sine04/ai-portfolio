import pytest

from conftest import FakeAPI, make_om
from meteo_mcp.openmeteo import OpenMeteoError, summarize


def test_geocode_and_country_filter(fake_api):
    om = make_om(fake_api)
    assert [h["pays"] for h in om.geocode("Brest")] == ["Biélorussie", "France"]
    assert om.geocode("Brest", country="fr")[0]["region"] == "Bretagne"
    assert om.geocode("Inconnue") == []
    with pytest.raises(OpenMeteoError):
        om.geocode("B")
    with pytest.raises(OpenMeteoError):
        om.geocode("Brest", country="France")


def test_resolve_flags_homonyms(fake_api):
    om = make_om(fake_api)
    p = om.resolve("Brest", None, None)
    assert p["pays"] == "Biélorussie" and p["homonymes"] == ["Brest (Bretagne, France)"]
    assert "homonymes" not in om.resolve("Lyon", None, None)
    assert om.resolve(None, 48.0, -4.0)["latitude"] == 48.0
    for bad in [(None, None, None), ("Inconnue", None, None), (None, 95.0, 0.0)]:
        with pytest.raises(OpenMeteoError):
            om.resolve(*bad)


def test_history_validation(fake_api):
    om = make_om(fake_api)
    for start, end in [("2025-02-01", "2025-01-01"), ("2024-01-01", "2025-06-01"), ("2026-12-01", "2026-12-08"),
                       ("01/02/2025", "2025-02-03"), ("1939-01-01", "1939-01-02")]:
        with pytest.raises(OpenMeteoError):
            om.history(45.0, 4.0, start, end)


def test_history_falls_back_when_quota_exceeded():
    api = FakeAPI(quota_exceeded={"archive-api"})
    h = make_om(api).history(45.0, 4.0, "2025-07-01", "2025-07-03")
    assert h["source"] == "historical-forecast"
    api = FakeAPI(quota_exceeded={"archive-api", "historical-forecast-api"})
    h = make_om(api).history(45.0, 4.0, "2026-10-01", "2026-10-31")
    assert h["source"] == "recent" and len(h["jours"]) == 31
    with pytest.raises(OpenMeteoError, match="quota"):   # trop ancien pour « recent », autres sources épuisées
        make_om(api).history(45.0, 4.0, "2025-07-01", "2025-07-03")


def test_fixed_source_and_cache(tmp_path):
    api = FakeAPI()
    om = make_om(api, history_source="recent", cache_dir=tmp_path)
    h1 = om.history(45.0, 4.0, "2026-10-01", "2026-10-02")
    n = len(api.requests)
    h2 = om.history(45.0, 4.0, "2026-10-01", "2026-10-02")
    assert h1 == h2 and len(api.requests) == n and h1["source"] == "recent"
    assert any(tmp_path.iterdir())


def test_summary_values():
    rows = [{"date": f"2026-10-0{i + 1}", "temp_max_c": t, "temp_min_c": None if t is None else t - 8, "precip_mm": p}
            for i, (t, p) in enumerate([(20.0, 0.0), (25.5, 1.0), (18.0, 12.4), (None, None)])]
    s = summarize(rows)
    assert s["temp_max_record_c"] == 25.5 and s["date_plus_chaude"] == "2026-10-02"
    assert s["date_plus_froide"] == "2026-10-03" and s["cumul_precip_mm"] == 13.4
    assert s["jours_de_pluie_sup_1mm"] == 2 and s["jours_sans_donnees"] == 1
    assert s["moyenne_temp_max_c"] == 21.17


def test_forecast_and_air(fake_api):
    om = make_om(fake_api)
    f = om.forecast(45.0, 4.0, days=3)
    assert len(f["jours"]) == 3 and f["jours"][1]["temps"] == "pluie faible" and f["jours"][0]["proba_pluie_pct"] == 40
    with pytest.raises(OpenMeteoError):
        om.forecast(45.0, 4.0, days=17)
    assert om.air_quality(45.0, 4.0)["qualite"] == "médiocre"
