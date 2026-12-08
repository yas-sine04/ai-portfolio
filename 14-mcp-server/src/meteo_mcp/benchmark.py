"""Benchmark météo : questions en langage naturel, vérité terrain calculée par des appels directs à
l'API (code indépendant du serveur MCP : on ne note pas le serveur avec son propre code).

Source de l'historique figée pour tout le benchmark : l'API de prévision, qui sert les ~92 derniers
jours (source « recent » du serveur). Le jour des mesures (8 décembre 2026), les quotas journaliers de
la réanalyse ERA5 et des prévisions archivées étaient épuisés pour l'adresse IP partagée de la machine :
les questions portent donc sur septembre-novembre 2026, et le serveur est lancé avec
METEO_SOURCE_HISTORIQUE=recent. Les réponses de l'API sont mises en cache pour rejouer le benchmark.

Types de vérité terrain :
  day    : valeur d'une variable un jour donné ;
  agg    : agrégat sur une période (sum, mean, max, min, rain_days, argmax, argmin) ;
  diff   : écart entre deux villes (même variable, même jour) ;
  which  : laquelle de deux villes a la plus grande valeur d'un agrégat ;
  geo    : champ du géocodage (altitude, région…).

  python -m meteo_mcp.benchmark      → data/dev.jsonl (mise au point) et data/benchmark.jsonl (test)
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import httpx

GEO = "https://geocoding-api.open-meteo.com/v1/search"
HIST = "https://api.open-meteo.com/v1/forecast"
DATA = Path(__file__).resolve().parents[2] / "data"
CACHE = DATA / "gold_cache"
OUT = DATA / "benchmark.jsonl"
DEV_OUT = DATA / "dev.jsonl"
VARS = {"tmax": "temperature_2m_max", "tmin": "temperature_2m_min", "pluie": "precipitation_sum",
        "vent": "wind_speed_10m_max"}

# (id, question, spécification). Lieux : (nom, code pays).
DEV_SPEC = [   # jeu de mise au point (exécuté une première fois en pilote, voir README)
    # --- valeur d'un jour
    ("j01", "Quelle a été la température maximale à Lyon le 15 septembre 2026, en °C ?",
     {"kind": "day", "place": ("Lyon", "FR"), "var": "tmax", "date": "2026-09-15", "tol": 0.15}),
    ("j02", "Quelle a été la température minimale à Strasbourg le 20 novembre 2026, en °C ?",
     {"kind": "day", "place": ("Strasbourg", "FR"), "var": "tmin", "date": "2026-11-20", "tol": 0.15}),
    ("j03", "Combien de millimètres de pluie sont tombés à Rennes le 22 octobre 2026 ?",
     {"kind": "day", "place": ("Rennes", "FR"), "var": "pluie", "date": "2026-10-22", "tol": 0.15}),
    ("j04", "Quelle a été la vitesse maximale du vent à Marseille le 3 novembre 2026, en km/h ?",
     {"kind": "day", "place": ("Marseille", "FR"), "var": "vent", "date": "2026-11-03", "tol": 0.15}),
    ("j05", "Quelle température maximale a-t-il fait à Brest, en France, le 1er octobre 2026 ?",
     {"kind": "day", "place": ("Brest", "FR"), "var": "tmax", "date": "2026-10-01", "tol": 0.15}),
    ("j06", "Quelle a été la température maximale à Saint-Denis, à La Réunion, le 15 novembre 2026 ?",
     {"kind": "day", "place": ("Saint-Denis", "RE"), "var": "tmax", "date": "2026-11-15", "tol": 0.15}),
    # --- agrégats sur une période
    ("a01", "Quel a été le cumul de pluie à Brest (France) en novembre 2026, en mm ?",
     {"kind": "agg", "place": ("Brest", "FR"), "var": "pluie", "op": "sum", "start": "2026-11-01", "end": "2026-11-30", "tol": 0.3}),
    ("a02", "Combien de jours de pluie (au moins 1 mm) y a-t-il eu à Lille en octobre 2026 ?",
     {"kind": "agg", "place": ("Lille", "FR"), "var": "pluie", "op": "rain_days", "start": "2026-10-01", "end": "2026-10-31", "tol": 0}),
    ("a03", "Quel a été le jour le plus chaud à Marseille en octobre 2026 ?",
     {"kind": "agg", "place": ("Marseille", "FR"), "var": "tmax", "op": "argmax", "start": "2026-10-01", "end": "2026-10-31"}),
    ("a04", "Quelle a été la température la plus basse relevée à Grenoble en novembre 2026 ?",
     {"kind": "agg", "place": ("Grenoble", "FR"), "var": "tmin", "op": "min", "start": "2026-11-01", "end": "2026-11-30", "tol": 0.15}),
    ("a05", "Quelle a été la moyenne des températures maximales à Toulouse en octobre 2026 ?",
     {"kind": "agg", "place": ("Toulouse", "FR"), "var": "tmax", "op": "mean", "start": "2026-10-01", "end": "2026-10-31", "tol": 0.15}),
    ("a06", "Quel a été le cumul de pluie à Nice en octobre 2026, en mm ?",
     {"kind": "agg", "place": ("Nice", "FR"), "var": "pluie", "op": "sum", "start": "2026-10-01", "end": "2026-10-31", "tol": 0.3}),
    ("a07", "Quelle a été la température maximale la plus élevée à Paris entre le 7 septembre et le 30 novembre 2026 ?",
     {"kind": "agg", "place": ("Paris", "FR"), "var": "tmax", "op": "max", "start": "2026-09-07", "end": "2026-11-30", "tol": 0.15}),
    ("a08", "Quel a été le jour le plus froid à Clermont-Ferrand en novembre 2026 (température minimale) ?",
     {"kind": "agg", "place": ("Clermont-Ferrand", "FR"), "var": "tmin", "op": "argmin", "start": "2026-11-01", "end": "2026-11-30"}),
    ("a09", "Combien de jours de pluie (au moins 1 mm) à Bordeaux en novembre 2026 ?",
     {"kind": "agg", "place": ("Bordeaux", "FR"), "var": "pluie", "op": "rain_days", "start": "2026-11-01", "end": "2026-11-30", "tol": 0}),
    ("a10", "Quel a été le cumul de pluie à Montpellier du 7 septembre au 30 novembre 2026, en mm ?",
     {"kind": "agg", "place": ("Montpellier", "FR"), "var": "pluie", "op": "sum", "start": "2026-09-07", "end": "2026-11-30", "tol": 0.5}),
    # --- comparaisons entre villes
    ("c01", "Quelle ville a reçu le plus de pluie en octobre 2026 : Nice ou Bordeaux ?",
     {"kind": "which", "places": [("Nice", "FR"), ("Bordeaux", "FR")], "var": "pluie", "op": "sum", "start": "2026-10-01", "end": "2026-10-31"}),
    ("c02", "De combien de degrés la température maximale à Marseille dépassait-elle celle de Lille le 20 septembre 2026 ?",
     {"kind": "diff", "places": [("Marseille", "FR"), ("Lille", "FR")], "var": "tmax", "date": "2026-09-20", "tol": 0.25}),
    ("c03", "Quelle ville a eu la moyenne des températures maximales la plus élevée en novembre 2026 : Ajaccio ou Perpignan ?",
     {"kind": "which", "places": [("Ajaccio", "FR"), ("Perpignan", "FR")], "var": "tmax", "op": "mean", "start": "2026-11-01", "end": "2026-11-30"}),
    ("c04", "Quel écart de température minimale y avait-il entre Nice et Strasbourg le 25 novembre 2026 (Nice moins Strasbourg) ?",
     {"kind": "diff", "places": [("Nice", "FR"), ("Strasbourg", "FR")], "var": "tmin", "date": "2026-11-25", "tol": 0.25}),
    # --- géocodage
    ("g01", "Quelle est l'altitude de Chamonix-Mont-Blanc, en mètres, selon le service de géocodage ?",
     {"kind": "geo", "place": ("Chamonix-Mont-Blanc", "FR"), "field": "elevation", "tol": 0.5}),
    ("g02", "Dans quelle région administrative se trouve la commune de Mende ?",
     {"kind": "geo", "place": ("Mende", "FR"), "field": "admin1"}),
    ("g03", "Quelle est la population de la ville d'Annecy selon le service de géocodage ?",
     {"kind": "geo", "place": ("Annecy", "FR"), "field": "population", "tol": 0}),
]


# Jeu de test : mêmes gabarits, autres villes et autres dates ; exécuté une seule fois.
TEST_SPEC = [
    ("t01", "Quelle a été la température maximale à Nantes le 25 septembre 2026, en °C ?",
     {"kind": "day", "place": ("Nantes", "FR"), "var": "tmax", "date": "2026-09-25", "tol": 0.15}),
    ("t02", "Quelle a été la température minimale à Dijon le 28 novembre 2026, en °C ?",
     {"kind": "day", "place": ("Dijon", "FR"), "var": "tmin", "date": "2026-11-28", "tol": 0.15}),
    ("t03", "Combien de millimètres de pluie sont tombés à Toulon le 1er octobre 2026 ?",
     {"kind": "day", "place": ("Toulon", "FR"), "var": "pluie", "date": "2026-10-01", "tol": 0.15}),
    ("t04", "Quelle a été la vitesse maximale du vent à Nice le 10 octobre 2026, en km/h ?",
     {"kind": "day", "place": ("Nice", "FR"), "var": "vent", "date": "2026-10-10", "tol": 0.15}),
    ("t05", "Quelle température maximale a-t-il fait à Valence, dans la Drôme, le 12 octobre 2026 ?",
     {"kind": "day", "place": ("Valence", "FR"), "var": "tmax", "date": "2026-10-12", "tol": 0.15}),
    ("t06", "Quelle a été la température minimale à Saint-Pierre, à La Réunion, le 20 octobre 2026 ?",
     {"kind": "day", "place": ("Saint-Pierre", "RE"), "var": "tmin", "date": "2026-10-20", "tol": 0.15}),
    ("t07", "Quel a été le cumul de pluie à Rennes en octobre 2026, en mm ?",
     {"kind": "agg", "place": ("Rennes", "FR"), "var": "pluie", "op": "sum", "start": "2026-10-01", "end": "2026-10-31", "tol": 0.3}),
    ("t08", "Combien de jours de pluie (au moins 1 mm) y a-t-il eu à Strasbourg en novembre 2026 ?",
     {"kind": "agg", "place": ("Strasbourg", "FR"), "var": "pluie", "op": "rain_days", "start": "2026-11-01", "end": "2026-11-30", "tol": 0}),
    ("t09", "Quel a été le jour le plus chaud à Lyon entre le 7 et le 30 septembre 2026 ?",
     {"kind": "agg", "place": ("Lyon", "FR"), "var": "tmax", "op": "argmax", "start": "2026-09-07", "end": "2026-09-30"}),
    ("t10", "Quelle a été la température la plus basse relevée à Limoges en novembre 2026 ?",
     {"kind": "agg", "place": ("Limoges", "FR"), "var": "tmin", "op": "min", "start": "2026-11-01", "end": "2026-11-30", "tol": 0.15}),
    ("t11", "Quelle a été la moyenne des températures maximales à Nancy en novembre 2026 ?",
     {"kind": "agg", "place": ("Nancy", "FR"), "var": "tmax", "op": "mean", "start": "2026-11-01", "end": "2026-11-30", "tol": 0.15}),
    ("t12", "Quel a été le cumul de pluie à Pau en novembre 2026, en mm ?",
     {"kind": "agg", "place": ("Pau", "FR"), "var": "pluie", "op": "sum", "start": "2026-11-01", "end": "2026-11-30", "tol": 0.3}),
    ("t13", "Quelle a été la température maximale la plus élevée à Marseille entre le 7 septembre et le 30 novembre 2026 ?",
     {"kind": "agg", "place": ("Marseille", "FR"), "var": "tmax", "op": "max", "start": "2026-09-07", "end": "2026-11-30", "tol": 0.15}),
    ("t14", "Quel a été le jour le plus froid à Besançon en octobre 2026 (température minimale) ?",
     {"kind": "agg", "place": ("Besançon", "FR"), "var": "tmin", "op": "argmin", "start": "2026-10-01", "end": "2026-10-31"}),
    ("t15", "Combien de jours de pluie (au moins 1 mm) à Lille en novembre 2026 ?",
     {"kind": "agg", "place": ("Lille", "FR"), "var": "pluie", "op": "rain_days", "start": "2026-11-01", "end": "2026-11-30", "tol": 0}),
    ("t16", "Quel a été le cumul de pluie à Ajaccio du 7 septembre au 30 novembre 2026, en mm ?",
     {"kind": "agg", "place": ("Ajaccio", "FR"), "var": "pluie", "op": "sum", "start": "2026-09-07", "end": "2026-11-30", "tol": 0.5}),
    ("t17", "Quelle ville a reçu le plus de pluie en novembre 2026 : Brest ou Toulouse ?",
     {"kind": "which", "places": [("Brest", "FR"), ("Toulouse", "FR")], "var": "pluie", "op": "sum", "start": "2026-11-01", "end": "2026-11-30"}),
    ("t18", "Quel écart de température maximale y avait-il entre Nice et Paris le 15 octobre 2026 (Nice moins Paris) ?",
     {"kind": "diff", "places": [("Nice", "FR"), ("Paris", "FR")], "var": "tmax", "date": "2026-10-15", "tol": 0.25}),
    ("t19", "Quelle ville a eu la moyenne des températures minimales la plus élevée en octobre 2026 : Bordeaux ou Lyon ?",
     {"kind": "which", "places": [("Bordeaux", "FR"), ("Lyon", "FR")], "var": "tmin", "op": "mean", "start": "2026-10-01", "end": "2026-10-31"}),
    ("t20", "Quel écart de température minimale y avait-il entre Perpignan et Reims le 10 novembre 2026 (Perpignan moins Reims) ?",
     {"kind": "diff", "places": [("Perpignan", "FR"), ("Reims", "FR")], "var": "tmin", "date": "2026-11-10", "tol": 0.25}),
    ("t21", "Quelle est l'altitude de Briançon, en mètres, selon le service de géocodage ?",
     {"kind": "geo", "place": ("Briançon", "FR"), "field": "elevation", "tol": 0.5}),
    ("t22", "Dans quelle région administrative se trouve la commune de Quimper ?",
     {"kind": "geo", "place": ("Quimper", "FR"), "field": "admin1"}),
    ("t23", "Quelle est la population de la ville de La Rochelle selon le service de géocodage ?",
     {"kind": "geo", "place": ("La Rochelle", "FR"), "field": "population", "tol": 0}),
]


class Gold:
    def __init__(self, http: httpx.Client | None = None):
        self.http = http or httpx.Client(timeout=30, headers={"User-Agent": "meteo-mcp-benchmark/1.0 (educational)"})

    def _get(self, url, params):
        key = json.dumps([url, params], sort_keys=True)
        path = CACHE / f"{_sha(key)}.json"
        if path.exists():
            return json.loads(path.read_text())
        r = self.http.get(url, params=params)
        r.raise_for_status()
        data = r.json()
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    def place(self, name, cc):
        res = self._get(GEO, {"name": name, "count": 1, "language": "fr", "countryCode": cc})["results"][0]
        return res

    def series(self, place, var, start, end):
        p = self.place(*place)
        d = self._get(HIST, {"latitude": p["latitude"], "longitude": p["longitude"], "start_date": start,
                             "end_date": end, "daily": VARS[var], "timezone": "auto"})["daily"]
        return list(zip(d["time"], d[VARS[var]]))

    def agg(self, place, var, op, start, end):
        s = [(t, v) for t, v in self.series(place, var, start, end) if v is not None]
        vals = [v for _, v in s]
        return {"sum": lambda: sum(vals), "mean": lambda: statistics.mean(vals), "max": lambda: max(vals),
                "min": lambda: min(vals), "rain_days": lambda: sum(v >= 1.0 for v in vals),
                "argmax": lambda: max(s, key=lambda x: x[1])[0], "argmin": lambda: min(s, key=lambda x: x[1])[0]}[op]()


def _sha(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def build(spec: list) -> list[dict]:
    g = Gold()
    rows = []
    for qid, question, sp in spec:
        kind, row = sp["kind"], {"id": qid, "question": question, "kind": sp["kind"]}
        if kind == "day":
            gold = dict(g.series(sp["place"], sp["var"], sp["date"], sp["date"]))[sp["date"]]
        elif kind == "agg":
            gold = g.agg(sp["place"], sp["var"], sp["op"], sp["start"], sp["end"])
        elif kind == "diff":
            a, b = (dict(g.series(p, sp["var"], sp["date"], sp["date"]))[sp["date"]] for p in sp["places"])
            gold = a - b
        elif kind == "which":
            vals = {p[0]: g.agg(p, sp["var"], sp["op"], sp["start"], sp["end"]) for p in sp["places"]}
            gold = max(vals, key=vals.get)
            row["detail"] = {k: round(v, 2) for k, v in vals.items()}
            if abs(vals[sp["places"][0][0]] - vals[sp["places"][1][0]]) < 0.5:
                raise SystemExit(f"{qid} : écart trop faible pour une question fiable ({vals})")
        else:
            gold = g.place(*sp["place"])[sp["field"]]
        if isinstance(gold, str):
            row["answer_type"] = "date" if sp.get("op") in ("argmax", "argmin") else "text"
            row["gold"] = gold if row["answer_type"] == "date" else [gold.lower()]
            if row["answer_type"] == "date":   # pas d'ex-aequo, sinon la question est ambiguë
                s = [v for _, v in g.series(sp["place"], sp["var"], sp["start"], sp["end"])]
                best = max(s) if sp["op"] == "argmax" else min(s)
                if s.count(best) > 1:
                    raise SystemExit(f"{qid} : ex-aequo, question ambiguë")
        else:
            row["answer_type"], row["gold"] = "number", round(float(gold), 4)
            row["tol"] = sp.get("tol", 0.15)
        row["spec"] = {k: v for k, v in sp.items() if k not in ("kind", "tol")}
        rows.append(row)
    return rows


def main():
    for spec, out in ((DEV_SPEC, DEV_OUT), (TEST_SPEC, OUT)):
        rows = build(spec)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{out.name} : {len(rows)} questions")
        for r in rows:
            print(f"  {r['id']} {r['answer_type']:6} {r['gold']}  {r.get('detail', '')}")


if __name__ == "__main__":
    main()
