"""Prépare le contexte de l'image du service : modèle du registre, référence de dérive, code minimal."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import taxi_eta
from taxi_eta import data

from . import config, drift, model, service, windows


def run(dest: Path) -> dict:
    champion = model.load_champion()
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "model").mkdir(parents=True)
    art = next(config.WORK.glob("champion-v*")) / "artifacts"
    for f in ("model.txt", "meta.json"):
        shutil.copy(art / f, dest / "model" / f)
    data.zone_table().to_csv(dest / "model" / "zones.csv")
    ref = windows.reference()
    frame = drift.monitoring_frame(ref, champion.predict(ref))
    (dest / "model" / "reference.json").write_text(json.dumps(service.reference_histograms(frame, champion.label)))
    pkg = dest / "taxi_eta"
    pkg.mkdir()
    for f in ("__init__.py", "config.py", "features.py"):
        shutil.copy(Path(taxi_eta.__file__).with_name(f), pkg / f)
    shutil.copy(Path(service.__file__), dest / "service.py")
    shutil.copy(config.PROJECT / "monitoring" / "service" / "requirements.txt", dest / "requirements.txt")
    return {"dossier": str(dest), "modele": champion.label}
