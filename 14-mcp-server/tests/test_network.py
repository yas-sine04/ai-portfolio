"""Tests contre les vraies API Open-Meteo (désactivés par défaut : pytest -m network)."""
import pytest

from meteo_mcp.openmeteo import OpenMeteo

pytestmark = pytest.mark.network


def test_geocode_real():
    hits = OpenMeteo().geocode("Montpellier", count=1, country="FR")
    assert hits and hits[0]["region"] == "Occitanie"


def test_forecast_real():
    f = OpenMeteo().forecast(43.61, 3.88, days=2)
    assert len(f["jours"]) == 2 and f["jours"][0]["temp_max_c"] is not None
