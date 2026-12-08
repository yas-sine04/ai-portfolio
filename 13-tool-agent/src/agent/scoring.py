"""Notation automatique des réponses.

On lit la dernière ligne « RÉPONSE : … » (à défaut, la dernière ligne non vide). Une réponse numérique
est juste si l'un des nombres qu'elle contient est à moins de `tol` de la vérité terrain ; pour une
question en pourcentage, la même valeur exprimée en fraction (0,4271 pour 42,71 %) est acceptée.
Une réponse textuelle est juste si elle contient l'un des alias (comparaison sans accents ni casse).
"""
from __future__ import annotations

import math
import re
import unicodedata

_ANSWER = re.compile(r"R[ÉE]PONSE\s*:\s*(.+)", re.IGNORECASE)
# Nombre à la française ou à l'anglaise : 1 234,56 / 1234.56 / 12 464 / -3,5 / 1e6
_NUMBER = re.compile(r"[-−]?\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?|[-−]?\d{1,3},\d{3}\.\d+|"
                     r"[-−]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|[-−]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize_text(s: str) -> str:
    s = strip_accents(s).lower().replace("’", "'")
    return re.sub(r"\s+", " ", re.sub(r"[^\w' -]", " ", s)).strip()


def extract_answer(text: str | None) -> str:
    if not text:
        return ""
    matches = _ANSWER.findall(text)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def parse_numbers(s: str) -> list[float]:
    out = []
    for m in _NUMBER.findall(s):
        m = m.replace("−", "-")
        m = re.sub(r"[ \u00a0\u202f]", "", m)
        if m.count(",") == 1 and "." not in m:
            m = m.replace(",", ".")
        elif "," in m:   # 1,234.5 (séparateur anglais des milliers)
            m = m.replace(",", "")
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def is_percent_question(question: str) -> bool:
    q = question.lower()
    return "%" in q or "pourcentage" in q


def score(item: dict, text: str | None) -> bool:
    answer = extract_answer(text)
    if not answer:
        return False
    if item["answer_type"] == "text":
        a = normalize_text(answer)
        return any(normalize_text(alias) in a for alias in item["gold"])
    gold, tol = float(item["gold"]), float(item.get("tol", 0.01))
    tol = max(tol, 1e-9 * abs(gold))
    candidates = parse_numbers(answer)
    if is_percent_question(item["question"]):
        candidates += [100 * x for x in candidates if abs(x) <= 1]
    return any(math.isfinite(x) and abs(x - gold) <= tol + 1e-9 for x in candidates)
