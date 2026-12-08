"""Extraction par LLM vers le schéma Pydantic `Receipt`, selon deux stratégies :

- "prompt"  : consignes + exemple de JSON dans le prompt ; la sortie est validée par Pydantic et,
              en cas d'erreur, renvoyée au modèle avec le message d'erreur (au plus MAX_RETRIES fois) ;
- "grammar" : même prompt, mais le serveur contraint le décodage avec une grammaire dérivée du
              schéma JSON : la sortie est syntaxiquement valide par construction. La validation
              Pydantic (types, bornes, plausibilité de la date) et les nouvelles tentatives restent actives.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from .config import MAX_RETRIES
from .schema import Receipt, json_schema

SYSTEM = """You extract structured data from OCR text of Malaysian shop receipts.
Return ONLY a JSON object with exactly these keys:
- "company": the seller's legal/business name as printed (usually near the top, often ending with SDN BHD), without registration numbers;
- "address": the seller's full address joined on one line, without phone, fax, email or registration numbers;
- "date": the purchase date in ISO format YYYY-MM-DD (receipts write day before month), or null if absent;
- "total": the final amount paid as a number (after tax and rounding), without currency.
Copy names and addresses exactly as printed; do not translate or correct them."""

EXAMPLE = '{"company": "ABC TRADING SDN BHD", "address": "NO 12, JALAN MAJU 3, 81100 JOHOR BAHRU, JOHOR", "date": "2018-03-25", "total": 31.50}'


def build_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Example of the expected format:\n{EXAMPLE}\n\nRECEIPT OCR:\n{text}\n\nJSON:"}]


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("aucun objet JSON dans la réponse")
    return json.loads(m.group(0))


@dataclass
class ExtractionResult:
    receipt: Receipt | None
    attempts: int
    errors: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict:
        r = self.receipt
        pred = ({"company": r.company, "address": r.address, "date": r.date.isoformat() if r.date else None,
                 "total": float(r.total)} if r else {"company": None, "address": None, "date": None, "total": None})
        return {"pred": pred, "valid": r is not None, "attempts": self.attempts, "errors": self.errors,
                "latency_s": round(self.latency_s, 3), "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}


def extract(llm, text: str, mode: str = "prompt", max_retries: int = MAX_RETRIES) -> ExtractionResult:
    if mode not in ("prompt", "grammar"):
        raise ValueError(mode)
    messages = build_messages(text)
    fmt = ({"type": "json_schema", "json_schema": {"name": "receipt", "schema": json_schema(), "strict": True}}
           if mode == "grammar" else None)
    res = ExtractionResult(None, 0)
    t0 = time.perf_counter()
    for attempt in range(1, max_retries + 2):
        res.attempts = attempt
        out = llm.chat(messages, max_tokens=250, temperature=0.0, response_format=fmt)
        res.prompt_tokens += out.prompt_tokens
        res.completion_tokens += out.completion_tokens
        try:
            res.receipt = Receipt.model_validate(parse_json(out.text))
            break
        except (ValueError, ValidationError) as exc:  # json.JSONDecodeError hérite de ValueError
            err = str(exc).split("\n For further information")[0][:500]
            res.errors.append(err)
            messages = messages + [
                {"role": "assistant", "content": out.text},
                {"role": "user", "content": f"Your JSON is invalid:\n{err}\nReturn the corrected JSON object only."}]
    res.latency_s = time.perf_counter() - t0
    return res
