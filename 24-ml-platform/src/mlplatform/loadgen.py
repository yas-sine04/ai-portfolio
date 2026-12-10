"""Client de démonstration : rejoue les courses réelles d'une semaine contre le service, une requête par course,
puis renvoie la durée réelle quelques secondes plus tard sur /retour, comme le ferait l'application du chauffeur."""
from __future__ import annotations

import time
from collections import deque

import httpx
import pandas as pd
from taxi_eta import data

from . import ingest


def week_sample(week: str, n: int, seed: int = 1) -> pd.DataFrame:
    start = pd.Timestamp(week)
    end = start + pd.Timedelta(days=7)
    months = list(pd.period_range(start, end - pd.Timedelta(seconds=1), freq="M").strftime("%Y-%m"))
    df, _ = data.load_months(months, raw=ingest.SOURCE)
    df = df[(df["pickup_datetime"] >= start) & (df["pickup_datetime"] < end)]
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)   # toute la semaine, mélangée


def run(url: str, week: str, minutes: float, rate: float = 40.0, delay_s: float = 5.0, log=print) -> dict:
    trips = week_sample(week, int(minutes * 60 * rate) + 100)
    pending: deque[tuple[float, str, float]] = deque()
    sent = fed = errors = 0
    versions: dict[int, int] = {}
    t0 = time.time()
    with httpx.Client(base_url=url, timeout=10) as client:
        for r in trips.itertuples():
            if time.time() - t0 > minutes * 60:
                break
            course = {"pickup_datetime": r.pickup_datetime.isoformat(), "PULocationID": int(r.PULocationID),
                      "DOLocationID": int(r.DOLocationID),
                      "passenger_count": None if pd.isna(r.passenger_count) else float(r.passenger_count)}
            try:
                resp = client.post("/predict", json={"courses": [course]})
                resp.raise_for_status()
            except httpx.HTTPError:
                errors += 1
                continue
            body = resp.json()
            versions[body["version"]] = versions.get(body["version"], 0) + 1
            pending.append((time.time() + delay_s, body["ids"][0], float(r.duration_min)))
            sent += 1
            now = time.time()
            due = []
            while pending and pending[0][0] <= now:
                _, i, real = pending.popleft()
                due.append({"id": i, "duree_reelle_min": real})
            if due:
                fed += client.post("/retour", json={"retours": due}).json()["pris_en_compte"]
            pause = sent / rate - (time.time() - t0)
            if pause > 0:
                time.sleep(pause)
            if sent % 4000 == 0:
                log(f"{week} : {sent} prédictions, {fed} retours ({time.time() - t0:.0f} s), versions {versions}")
    return {"semaine": week, "predictions": sent, "retours": fed, "erreurs": errors, "versions": versions,
            "duree_s": round(time.time() - t0)}
