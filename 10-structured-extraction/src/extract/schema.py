"""Schéma Pydantic d'un reçu : c'est le contrat de sortie. Toute réponse du LLM est validée contre
lui ; une réponse invalide déclenche une nouvelle tentative avec le message d'erreur."""
from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    company: str = Field(min_length=2, max_length=120, description="Raison sociale du vendeur, telle qu'imprimée")
    address: str = Field(min_length=5, max_length=300, description="Adresse complète du vendeur, sur une ligne")
    date: dt.date | None = Field(description="Date d'achat au format ISO AAAA-MM-JJ, null si absente")
    total: Decimal = Field(ge=0, max_digits=10, decimal_places=2, description="Montant total payé, sans devise")

    @field_validator("date")
    @classmethod
    def plausible_date(cls, v: dt.date | None) -> dt.date | None:
        if v is not None and not (dt.date(2000, 1, 1) <= v <= dt.date(2030, 12, 31)):
            raise ValueError("date hors de la plage plausible 2000-2030 : vérifier l'ordre jour/mois/année")
        return v


def json_schema() -> dict:
    """Schéma JSON utilisé pour le décodage contraint (grammaire générée par le serveur)."""
    return {
        "type": "object",
        "properties": {
            "company": {"type": "string"},
            "address": {"type": "string"},
            "date": {"anyOf": [{"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}, {"type": "null"}]},
            "total": {"type": "number"},
        },
        "required": ["company", "address", "date", "total"],
        "additionalProperties": False,
    }
