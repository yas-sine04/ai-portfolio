"""Ingestion : chaque mois brut passe le contrat de données du projet 20 avant d'entrer dans le lac.

Un mois conforme va dans brut/, un mois refusé dans quarantaine/ : l'entraînement ne lit que brut/.
Le rapport de chaque contrôle est rangé à côté (controles/AAAA-MM.json). Seul un opérateur peut sortir un mois de
quarantaine (`release`), avec un motif écrit dans ce rapport.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from model_ci import datacheck

from . import config
from .storage import Store

SOURCE = Path(os.environ.get("PLATEFORME_SOURCE", config.PROJECT.parent / "data" / "raw" / "nyc_taxi"))
ZONES = "referentiel/taxi_zones"


def month_file(month: str) -> str:
    return f"yellow_tripdata_{month}.parquet"


def run(months: list[str], lake: Store, source: Path | None = None, log=print) -> list[dict]:
    source = source or SOURCE
    reference = source / month_file(config.REFERENCE_MONTH)
    out = []
    for m in months:
        path = source / month_file(m)
        report = datacheck.validate(path, m, reference, config.REFERENCE_MONTH)
        dest = "brut" if report["ok"] else "quarantaine"
        lake.put_file(path, f"{dest}/{month_file(m)}")
        lake.put_bytes(f"controles/{m}.json", json.dumps(report, ensure_ascii=False, indent=1).encode())
        failed = [c["controle"] for c in report["controles"] if not c["ok"]]
        log(f"{m} : {'accepté' if report['ok'] else 'quarantaine'}"
            + (f" ({', '.join(failed)})" if failed else ""))
        out.append({"mois": m, "destination": dest, "echecs": failed})
    for f in sorted((source / "zones" / "taxi_zones").iterdir()):
        lake.put_file(f, f"{ZONES}/{f.name}")
    return out


def release(month: str, reason: str, lake: Store, log=print) -> dict:
    """Levée de quarantaine décidée par un opérateur : le mois passe dans brut/, le motif rejoint le rapport.

    Reprise possible à tout moment : brut/ est écrit avant que quarantaine/ ne soit effacé.
    """
    if not reason.strip():
        raise ValueError("un motif est obligatoire pour lever une quarantaine")
    src, dst = f"quarantaine/{month_file(month)}", f"brut/{month_file(month)}"
    if not lake.exists(src):
        raise FileNotFoundError(f"{month} n'est pas en quarantaine")
    report = json.loads(lake.get_bytes(f"controles/{month}.json"))
    report["liberation"] = {"motif": reason.strip(), "date": datetime.now(UTC).isoformat(timespec="seconds"),
                            "controles_en_echec": [c["controle"] for c in report["controles"] if not c["ok"]]}
    with tempfile.TemporaryDirectory() as tmp:
        lake.put_file(lake.get_file(src, Path(tmp) / month_file(month)), dst)
    lake.put_bytes(f"controles/{month}.json", json.dumps(report, ensure_ascii=False, indent=1).encode())
    lake.delete(src)
    log(f"{month} : sorti de quarantaine ({reason.strip()})")
    return report["liberation"]


def stage(months: list[str], lake: Store, cache: Path | None = None) -> Path:
    """Copie locale des mois acceptés (et du référentiel des zones) : les projets 19 et 20 lisent des fichiers."""
    cache = cache or config.CACHE
    for m in months:
        target = cache / month_file(m)
        if not target.exists():
            key = f"brut/{month_file(m)}"
            if not lake.exists(key):
                raise FileNotFoundError(f"{m} absent du lac (non ingéré, ou en quarantaine)")
            lake.get_file(key, target)
    zones = cache / "zones" / "taxi_zones"
    if not zones.exists():
        part = zones.with_name("taxi_zones.partiel")          # visible seulement une fois complet
        for key in lake.list(ZONES + "/"):
            lake.get_file(key, part / key.rsplit("/", 1)[1])
        part.rename(zones)
    return cache
