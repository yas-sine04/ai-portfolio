"""Test de charge simple : N requêtes avec C clients concurrents, latences p50/p95/p99 et débit.

Usage : python scripts/load_test.py --url http://localhost:8000 -n 1000 -c 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx

BASE = {"gender": "Female", "senior_citizen": False, "partner": "Yes", "dependents": "No", "tenure": 1,
        "phone_service": "Yes", "multiple_lines": "No", "internet_service": "Fiber optic",
        "online_security": "No", "online_backup": "Yes", "device_protection": "No", "tech_support": "No",
        "streaming_tv": "No", "streaming_movies": "No", "contract": "Month-to-month",
        "paperless_billing": "Yes", "payment_method": "Electronic check", "monthly_charges": 80.0}


def random_customer(rng: random.Random) -> dict:
    return {**BASE, "tenure": rng.randint(0, 72), "monthly_charges": round(rng.uniform(20, 115), 2),
            "contract": rng.choice(["Month-to-month", "One year", "Two year"])}


async def run(url: str, n: int, c: int, explain: bool) -> dict:
    rng = random.Random(0)
    latencies, errors = [], 0
    sem = asyncio.Semaphore(c)
    async with httpx.AsyncClient(base_url=url, timeout=30, trust_env=False) as client:
        async def one():
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                r = await client.post(f"/predict?explain={str(explain).lower()}", json=random_customer(rng))
                latencies.append((time.perf_counter() - t) * 1000)
                errors += r.status_code != 200
        await one()  # échauffement
        latencies.clear()
        t0 = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        wall = time.perf_counter() - t0
    q = statistics.quantiles(latencies, n=100)
    return {"explain": explain, "requests": n, "concurrency": c, "errors": errors,
            "throughput_rps": round(n / wall, 1), "p50_ms": round(q[49], 1), "p95_ms": round(q[94], 1),
            "p99_ms": round(q[98], 1)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("-c", type=int, default=8)
    a = p.parse_args()
    for explain in (False, True):
        print(json.dumps(asyncio.run(run(a.url, a.n, a.c, explain))))
