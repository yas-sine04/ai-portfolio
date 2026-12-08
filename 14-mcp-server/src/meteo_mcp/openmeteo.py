"""Client de l'API Open-Meteo (gratuite, sans clé) : géocodage, prévisions, historique, qualité de l'air.

Indépendant de MCP : le serveur (server.py) n'en est qu'une façade, ce qui permet de tester la logique
sans protocole et de réutiliser le client ailleurs.

Historique : trois sources possibles.
  - « archive » : réanalyse ERA5 (depuis 1940, environ 5 jours de retard) ;
  - « historical-forecast » : prévisions archivées des modèles haute résolution (depuis 2022) ;
  - « recent » : l'API de prévision elle-même, qui sert aussi les ~92 derniers jours.
En mode « auto », on les essaie dans cet ordre : si le quota journalier d'une API est dépassé (cela
arrive vite derrière une adresse IP partagée) ou si la période n'est pas couverte, on passe à la suivante.
La source réellement utilisée est toujours renvoyée avec les données.

Les réponses sur le passé (historique, géocodage) sont mises en cache sur disque si un dossier est
donné : elles ne changent pas, et un benchmark peut ainsi être rejoué à l'identique.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from .wmo import describe

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
USER_AGENT = "meteo-mcp/1.0 (educational project; python-httpx)"

DAILY_VARS = ["weather_code", "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
              "precipitation_sum", "wind_speed_10m_max"]
HISTORY_SOURCES = {"archive": (ARCHIVE_URL, dt.date(1940, 1, 1)),
                   "historical-forecast": (HIST_FORECAST_URL, dt.date(2022, 1, 1)),
                   "recent": (FORECAST_URL, None)}   # fenêtre glissante d'environ 92 jours
MAX_FORECAST_DAYS = 16
MAX_HISTORY_DAYS = 366
RAIN_DAY_MM = 1.0


class OpenMeteoError(Exception):
    """Erreur présentable à l'utilisateur ou au modèle (argument invalide, API indisponible)."""


class QuotaExceeded(OpenMeteoError):
    pass


def _check_coords(lat: float, lon: float) -> None:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise OpenMeteoError(f"coordonnées invalides ({lat}, {lon}) : latitude dans [-90, 90], longitude dans [-180, 180]")


def parse_date(s: str, name: str) -> dt.date:
    try:
        return dt.date.fromisoformat(s)
    except (TypeError, ValueError):
        raise OpenMeteoError(f"{name} invalide « {s} » : format attendu AAAA-MM-JJ") from None


class OpenMeteo:
    def __init__(self, http: httpx.Client | None = None, cache_dir: Path | None = None,
                 history_source: str | None = None, today: dt.date | None = None, retries: int = 2):
        self.http = http or httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT})
        self.cache_dir = cache_dir
        self.history_source = history_source or os.environ.get("METEO_SOURCE_HISTORIQUE", "auto")
        if self.history_source not in ("auto", *HISTORY_SOURCES):
            raise ValueError(f"source d'historique inconnue : {self.history_source}")
        self._today = today
        self.retries = retries

    @property
    def today(self) -> dt.date:
        return self._today or dt.date.today()

    # ------------------------------------------------------------------ HTTP
    def _get(self, url: str, params: dict, cache: bool = False) -> dict:
        path = None
        if cache and self.cache_dir:
            key = hashlib.sha1(json.dumps([url, params], sort_keys=True).encode()).hexdigest()[:16]
            path = self.cache_dir / f"{key}.json"
            if path.exists():
                return json.loads(path.read_text())["response"]
        for attempt in range(self.retries + 1):
            try:
                r = self.http.get(url, params=params)
            except httpx.TransportError as e:
                if attempt == self.retries:
                    raise OpenMeteoError(f"API Open-Meteo injoignable ({type(e).__name__})") from None
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code >= 500 and attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            break
        try:
            data = r.json()
        except ValueError:
            raise OpenMeteoError(f"réponse illisible de l'API (HTTP {r.status_code})") from None
        if r.status_code == 429 or (isinstance(data, dict) and "limit exceeded" in str(data.get("reason", "")).lower()):
            raise QuotaExceeded(f"quota de l'API dépassé : {data.get('reason', 'HTTP 429')}")
        if r.status_code >= 400 or (isinstance(data, dict) and data.get("error")):
            raise OpenMeteoError(f"l'API a refusé la requête : {data.get('reason', f'HTTP {r.status_code}')}")
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"url": url, "params": params, "response": data}, ensure_ascii=False))
        return data

    # ------------------------------------------------------------------ géocodage
    def geocode(self, name: str, count: int = 5, country: str | None = None) -> list[dict]:
        name = (name or "").strip()
        if len(name) < 2:
            raise OpenMeteoError("nom de lieu trop court (2 caractères minimum)")
        params = {"name": name, "count": max(1, min(count, 10)), "language": "fr", "format": "json"}
        if country:
            if len(country) != 2 or not country.isalpha():
                raise OpenMeteoError("pays : code ISO à 2 lettres attendu (FR, BE, CH…)")
            params["countryCode"] = country.upper()
        data = self._get(GEOCODING_URL, params, cache=True)
        return [{"nom": r["name"], "region": r.get("admin1"), "departement": r.get("admin2"),
                 "pays": r.get("country"), "code_pays": r.get("country_code"),
                 "latitude": r["latitude"], "longitude": r["longitude"], "altitude_m": r.get("elevation"),
                 "population": r.get("population"), "fuseau": r.get("timezone")}
                for r in data.get("results", [])]

    def resolve(self, place: str | None, lat: float | None, lon: float | None, country: str | None = None) -> dict:
        """Lieu nommé (premier résultat du géocodage) ou coordonnées explicites."""
        if lat is not None and lon is not None:
            _check_coords(lat, lon)
            return {"nom": place or f"{lat:.4f}, {lon:.4f}", "latitude": lat, "longitude": lon}
        if not place:
            raise OpenMeteoError("indiquez un lieu (nom) ou des coordonnées (latitude et longitude)")
        hits = self.geocode(place, count=5, country=country)
        if not hits:
            raise OpenMeteoError(f"lieu introuvable : « {place} ». Essayez chercher_lieu avec un autre nom.")
        best = dict(hits[0])
        # Homonymes (Brest en Biélorussie passe avant Brest en France) : on les signale au lieu de les taire.
        same = [h for h in hits[1:] if h["nom"].casefold() == best["nom"].casefold()]
        if same:
            best["homonymes"] = [f"{h['nom']} ({h.get('region') or '?'}, {h.get('pays') or '?'})" for h in same]
        return best

    # ------------------------------------------------------------------ prévisions
    def forecast(self, lat: float, lon: float, days: int = 7) -> dict:
        _check_coords(lat, lon)
        if not 1 <= days <= MAX_FORECAST_DAYS:
            raise OpenMeteoError(f"jours doit être compris entre 1 et {MAX_FORECAST_DAYS}")
        vars_ = [v for v in DAILY_VARS if v != "temperature_2m_mean"] + ["precipitation_probability_max"]
        data = self._get(FORECAST_URL, {"latitude": lat, "longitude": lon, "daily": ",".join(vars_),
                                        "timezone": "auto", "forecast_days": days})
        return {"fuseau": data.get("timezone"), "jours": _daily_rows(data)}

    # ------------------------------------------------------------------ historique
    def check_period(self, start: str, end: str) -> tuple[dt.date, dt.date]:
        """Validation sans réseau : appelée avant le géocodage pour échouer vite."""
        d0, d1 = parse_date(start, "date_debut"), parse_date(end, "date_fin")
        if d1 < d0:
            raise OpenMeteoError("date_fin doit être postérieure ou égale à date_debut")
        if (d1 - d0).days + 1 > MAX_HISTORY_DAYS:
            raise OpenMeteoError(f"période trop longue (au plus {MAX_HISTORY_DAYS} jours par appel)")
        if d1 >= self.today:
            raise OpenMeteoError("l'historique s'arrête à hier : utilisez previsions pour aujourd'hui et la suite")
        return d0, d1

    def history(self, lat: float, lon: float, start: str, end: str) -> dict:
        _check_coords(lat, lon)
        d0, d1 = self.check_period(start, end)
        sources = list(HISTORY_SOURCES) if self.history_source == "auto" else [self.history_source]
        errors = []
        for src in sources:
            url, first = HISTORY_SOURCES[src]
            # « recent » : fenêtre glissante vérifiée par l'API elle-même (après le cache, pour qu'un
            # benchmark mis en cache reste rejouable les jours suivants).
            if first and d0 < first:
                errors.append(f"{src} : données disponibles à partir du {first.isoformat()}")
                continue
            params = {"latitude": lat, "longitude": lon, "start_date": d0.isoformat(), "end_date": d1.isoformat(),
                      "daily": ",".join(DAILY_VARS), "timezone": "auto"}
            try:
                data = self._get(url, params, cache=True)
            except QuotaExceeded as e:
                errors.append(f"{src} : {e}")
                continue
            except OpenMeteoError as e:
                if len(sources) == 1:
                    raise
                errors.append(f"{src} : {e}")
                continue
            rows = _daily_rows(data)
            if src == "archive" and rows and all(r["temp_max_c"] is None for r in rows[-5:]) and len(sources) > 1:
                # ERA5 a quelques jours de retard : on complète avec l'autre source si la fin manque
                errors.append("archive : derniers jours pas encore disponibles")
                continue
            return {"source": src, "fuseau": data.get("timezone"), "jours": rows, "resume": summarize(rows)}
        raise OpenMeteoError("historique indisponible : " + " ; ".join(errors))

    # ------------------------------------------------------------------ qualité de l'air
    def air_quality(self, lat: float, lon: float) -> dict:
        _check_coords(lat, lon)
        data = self._get(AIR_URL, {"latitude": lat, "longitude": lon, "timezone": "auto",
                                   "current": "european_aqi,pm10,pm2_5,nitrogen_dioxide,ozone"})
        cur = data.get("current", {})
        aqi = cur.get("european_aqi")
        return {"heure": cur.get("time"), "indice_europeen": aqi, "qualite": _aqi_label(aqi),
                "pm10_ug_m3": cur.get("pm10"), "pm2_5_ug_m3": cur.get("pm2_5"),
                "no2_ug_m3": cur.get("nitrogen_dioxide"), "ozone_ug_m3": cur.get("ozone")}


def _daily_rows(data: dict) -> list[dict]:
    d = data.get("daily", {})
    rows = []
    for i, day in enumerate(d.get("time", [])):
        def g(k):
            v = d.get(k)
            return v[i] if v and i < len(v) else None
        rows.append({"date": day, "temps": describe(g("weather_code")) if g("weather_code") is not None else None,
                     "temp_max_c": g("temperature_2m_max"), "temp_min_c": g("temperature_2m_min"),
                     **({"temp_moy_c": g("temperature_2m_mean")} if "temperature_2m_mean" in d else {}),
                     "precip_mm": g("precipitation_sum"), "vent_max_kmh": g("wind_speed_10m_max"),
                     **({"proba_pluie_pct": g("precipitation_probability_max")}
                        if "precipitation_probability_max" in d else {})})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Agrégats calculés côté serveur : le modèle n'a pas à additionner 31 valeurs lui-même."""
    tmax = [(r["temp_max_c"], r["date"]) for r in rows if r["temp_max_c"] is not None]
    tmin = [(r["temp_min_c"], r["date"]) for r in rows if r["temp_min_c"] is not None]
    pr = [r["precip_mm"] for r in rows if r["precip_mm"] is not None]
    if not tmax:
        return {"jours": len(rows), "jours_sans_donnees": len(rows)}
    hot, cold = max(tmax), min(tmin)
    return {
        "jours": len(rows), "jours_sans_donnees": len(rows) - len(tmax),
        "temp_max_record_c": hot[0], "date_plus_chaude": hot[1],
        "temp_min_record_c": cold[0], "date_plus_froide": cold[1],
        "moyenne_temp_max_c": round(statistics.mean(t for t, _ in tmax), 2),
        "moyenne_temp_min_c": round(statistics.mean(t for t, _ in tmin), 2),
        "cumul_precip_mm": round(sum(pr), 2),
        f"jours_de_pluie_sup_{int(RAIN_DAY_MM)}mm": sum(p >= RAIN_DAY_MM for p in pr),
    }


def _aqi_label(aqi) -> str | None:
    if aqi is None:
        return None
    for bound, label in ((20, "bonne"), (40, "correcte"), (60, "moyenne"), (80, "médiocre"), (100, "très médiocre")):
        if aqi <= bound:
            return label
    return "extrêmement médiocre"
