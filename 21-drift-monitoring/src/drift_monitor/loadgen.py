"""Rejoue des courses réelles contre le service : une requête par course, puis la durée réelle quelques
secondes plus tard sur /retour, comme le ferait l'application à la fin de la course."""
from __future__ import annotations

import time
from collections import deque

import httpx
import pandas as pd

from . import windows


def run(url: str, week: str, minutes: float, rate: float = 40.0, delay_s: float = 5.0, log=print) -> dict:
    trips = windows.week(pd.Timestamp(week), sample=int(minutes * 60 * rate) + 100)
    trips = trips.sample(frac=1.0, random_state=1).reset_index(drop=True)     # tout le jour et toute la semaine
    pending: deque[tuple[float, str, float]] = deque()
    sent = fed = 0
    t0 = time.time()
    with httpx.Client(base_url=url, timeout=10) as client:
        for r in trips.itertuples():
            if time.time() - t0 > minutes * 60:
                break
            course = {"pickup_datetime": r.pickup_datetime.isoformat(), "PULocationID": int(r.PULocationID),
                      "DOLocationID": int(r.DOLocationID),
                      "passenger_count": None if pd.isna(r.passenger_count) else float(r.passenger_count)}
            resp = client.post("/predict", json={"courses": [course]})
            resp.raise_for_status()
            pending.append((time.time() + delay_s, resp.json()["ids"][0], float(r.duration_min)))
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
            if sent % 2000 == 0:
                log(f"{week} : {sent} prédictions, {fed} retours ({time.time() - t0:.0f} s)")
    return {"semaine": week, "predictions": sent, "retours": fed, "duree_s": round(time.time() - t0)}
