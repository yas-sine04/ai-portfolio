"""Comparaison prédiction / vérité terrain, champ par champ."""
from __future__ import annotations

import re
from difflib import SequenceMatcher


def norm_text(s: str | None) -> str:
    """Majuscules, ponctuation retirée, espaces normalisés : « Sdn. Bhd » == « SDN BHD »."""
    s = re.sub(r"[^A-Z0-9]+", " ", (s or "").upper())
    return " ".join(s.split())


def similarity(a: str | None, b: str | None) -> float:
    a, b = norm_text(a), norm_text(b)
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def field_match(field: str, pred, gold) -> bool:
    """Exact après normalisation (texte), égalité de date ISO, montant au centime près."""
    if field in ("company", "address"):
        return norm_text(pred) == norm_text(gold)
    if field == "date":
        return (str(pred) if pred is not None else None) == gold
    if field == "total":
        try:
            return pred is not None and gold is not None and abs(float(pred) - float(gold)) < 0.005
        except (TypeError, ValueError):
            return False
    raise KeyError(field)
