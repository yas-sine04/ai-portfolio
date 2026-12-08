"""Chargement de SROIE (reçus de caisse malaisiens, OCR ligne par ligne avec étiquettes).

La vérité terrain est reconstruite à partir des étiquettes des lignes OCR (company, address, date,
total) ; le texte donné aux méthodes d'extraction est l'OCR brut, sans aucune étiquette.
"""
from __future__ import annotations

import datetime as dt
import random
import re
from dataclasses import dataclass

from .config import N_DEV, N_TEST, RAW_PATH, SEED

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
_DMY = re.compile(r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4}|\d{2})(?!\d)")
_YMD = re.compile(r"(?<!\d)(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?!\d)")
_DMONY = re.compile(r"(?<!\d)(\d{1,2})[\s\-/]*([A-Za-z]{3})[A-Za-z]*[\s\-/,]*(\d{4}|\d{2})(?!\d)")
_MONDY = re.compile(r"\b([A-Za-z]{3})[A-Za-z]*\s+(\d{1,2}),?\s+(\d{4})(?!\d)")
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})*\.\d{2}(?!\d)|\d+\.\d{2}(?!\d)")


def _mk(y: int, m: int, d: int) -> dt.date | None:
    if y < 100:
        y += 2000
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def parse_date(text: str) -> dt.date | None:
    """Première date lisible du texte. Convention malaisienne : jour avant mois."""
    for pat, order in ((_YMD, "ymd"), (_DMY, "dmy")):
        for m in pat.finditer(text):
            a, b, c = (int(x) for x in m.groups())
            d = _mk(a, b, c) if order == "ymd" else _mk(c, b, a)
            if d:
                return d
    for m in _DMONY.finditer(text):
        mon = MONTHS.get(m.group(2).upper())
        if mon and (d := _mk(int(m.group(3)), mon, int(m.group(1)))):
            return d
    for m in _MONDY.finditer(text):
        mon = MONTHS.get(m.group(1).upper())
        if mon and (d := _mk(int(m.group(3)), mon, int(m.group(2)))):
            return d
    return None


def parse_amount(text: str) -> float | None:
    found = _AMOUNT.findall(text)
    return float(found[-1].replace(",", "")) if found else None


@dataclass
class Sample:
    sid: str
    text: str          # OCR brut, une ligne par élément détecté
    gold: dict         # company, address, date (ISO ou None), total (float ou None)


def build_samples(rows: list[list[dict]]) -> list[Sample]:
    out = []
    for i, ocr in enumerate(rows):
        by = lambda lab: [w["text"].strip() for w in ocr if w["label"] == lab]  # noqa: E731
        date = next((d for d in map(parse_date, by("date")) if d), None)
        totals = [a for a in map(parse_amount, by("total")) if a is not None]
        out.append(Sample(f"r{i:03d}", "\n".join(w["text"].strip() for w in ocr), {
            "company": " ".join(by("company")), "address": " ".join(by("address")),
            "date": date.isoformat() if date else None, "total": totals[-1] if totals else None}))
    return out


def load_samples() -> list[Sample]:
    import pyarrow.parquet as pq
    return build_samples([r["ocr"] for r in pq.read_table(RAW_PATH, columns=["ocr"]).to_pylist()])


def store_key(sample: Sample) -> str:
    """Identifiant du magasin (raison sociale normalisée) : plusieurs reçus viennent du même magasin."""
    return re.sub(r"[^A-Z0-9]", "", sample.gold["company"].upper())


def split(samples: list[Sample], seed: int = SEED, per_store: int = 3) -> dict[str, list[Sample]]:
    """dev (mise au point), test (évaluation finale), train (le reste : fine-tuning du projet 11).

    Découpage PAR MAGASIN : tous les reçus d'un même magasin tombent dans la même partie. Sinon un
    modèle entraîné pourrait « réciter » la raison sociale et l'adresse d'un magasin vu à l'entraînement.
    Dev et test prennent au plus `per_store` reçus par magasin, pour que quelques grandes enseignes
    (jusqu'à 44 reçus) ne dominent pas l'évaluation ; les autres reçus de ces magasins sont écartés.
    """
    groups: dict[str, list[int]] = {}
    for i, smp in enumerate(samples):
        groups.setdefault(store_key(smp), []).append(i)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    parts: dict[str, list[int]] = {"dev": [], "test": [], "train": []}
    for k in keys:
        target = "dev" if len(parts["dev"]) < N_DEV else "test" if len(parts["test"]) < N_TEST else "train"
        if target == "train":
            parts["train"] += groups[k]
        else:
            room = (N_DEV if target == "dev" else N_TEST) - len(parts[target])
            parts[target] += rng.sample(groups[k], min(per_store, len(groups[k]), room))
    return {name: [samples[i] for i in sorted(idx)] for name, idx in parts.items()}
