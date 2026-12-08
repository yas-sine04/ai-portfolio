"""Faux Open-Meteo : un transport httpx qui répond comme l'API, sans réseau."""
import datetime as dt

import httpx
import pytest

from meteo_mcp.openmeteo import OpenMeteo

PLACES = {
    "brest": [
        {"name": "Brest", "admin1": "Brest", "country": "Biélorussie", "country_code": "BY", "latitude": 52.1,
         "longitude": 23.7, "elevation": 140.0, "population": 300715, "timezone": "Europe/Minsk"},
        {"name": "Brest", "admin1": "Bretagne", "country": "France", "country_code": "FR", "latitude": 48.39,
         "longitude": -4.49, "elevation": 34.0, "population": 139342, "timezone": "Europe/Paris"},
    ],
    "lyon": [{"name": "Lyon", "admin1": "Auvergne-Rhône-Alpes", "country": "France", "country_code": "FR",
              "latitude": 45.75, "longitude": 4.85, "elevation": 170.0, "population": 522969, "timezone": "Europe/Paris"}],
}


def daily(start, end, with_mean=True):
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    days = [(d0 + dt.timedelta(i)).isoformat() for i in range((d1 - d0).days + 1)]
    n = len(days)
    out = {"time": days, "weather_code": [61 if i % 2 else 0 for i in range(n)],
           "temperature_2m_max": [10.0 + i for i in range(n)], "temperature_2m_min": [2.0 - i for i in range(n)],
           "precipitation_sum": [3.0 if i % 2 else 0.2 for i in range(n)], "wind_speed_10m_max": [20.0] * n}
    if with_mean:
        out["temperature_2m_mean"] = [6.0] * n
    return out


class FakeAPI:
    def __init__(self, quota_exceeded=()):
        self.quota_exceeded, self.requests = set(quota_exceeded), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host, p = request.url.host, request.url.params
        if host.split(".")[0] in self.quota_exceeded:
            return httpx.Response(429, json={"error": True, "reason": "Daily API request limit exceeded."})
        if host.startswith("geocoding"):
            hits = [h for h in PLACES.get(p["name"].lower(), [])
                    if "countryCode" not in p or h["country_code"] == p["countryCode"]]
            return httpx.Response(200, json={"results": hits[: int(p["count"])]} if hits else {"generationtime_ms": 0.1})
        if host.startswith("air-quality"):
            return httpx.Response(200, json={"current": {"time": "2026-12-08T12:00", "european_aqi": 61, "pm10": 47.5,
                                                         "pm2_5": 38.7, "nitrogen_dioxide": 62.9, "ozone": 4.0}})
        if "start_date" in p:
            if p["start_date"] < "2026-09-06" and host.startswith("api."):
                return httpx.Response(400, json={"error": True, "reason": "Parameter 'start_date' is out of allowed range"})
            return httpx.Response(200, json={"timezone": "Europe/Paris", "daily": daily(p["start_date"], p["end_date"])})
        n = int(p.get("forecast_days", 7))
        d = daily("2026-12-08", (dt.date(2026, 12, 8) + dt.timedelta(n - 1)).isoformat(), with_mean=False)
        d["precipitation_probability_max"] = [40] * n
        return httpx.Response(200, json={"timezone": "Europe/Paris", "daily": d})


@pytest.fixture
def fake_api():
    return FakeAPI()


def make_om(api, **kw):
    return OpenMeteo(http=httpx.Client(transport=httpx.MockTransport(api)), today=dt.date(2026, 12, 8), retries=0, **kw)
