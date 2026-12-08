"""Baseline par règles (expressions régulières et heuristiques de mise en page), mise au point sur
les reçus de dev uniquement. C'est ce qu'on écrirait sans LLM."""
from __future__ import annotations

import re

from .data import parse_amount, parse_date

_COMPANY_HINT = re.compile(r"\b(SDN\.?\s*BHD|BHD|ENTERPRISE|TRADING|RESTAURANT|STORE|MART|SHOP|CO\.|COMPANY|"
                           r"HARDWARE|BOOK|MARKET|S/B)\b", re.I)
_ADDRESS_HINT = re.compile(r"\b(JALAN|JLN|NO\.?|LOT|TAMAN|LORONG|BATU|KAWASAN|BANDAR|JOHOR|SELANGOR|KUALA|"
                           r"PETALING|SHAH ALAM|\d{5})\b", re.I)
_NOT_ADDRESS = re.compile(r"\b(TEL|FAX|GST|EMAIL|INVOICE|RECEIPT|DATE|CASHIER|WWW|PHONE|REG|COMPANY|CARELINE)\b|@"
                         r"|\(?\d{5,}-[A-Z]\)?", re.I)
_REGISTRATION = re.compile(r"\b(CO\.?\s*(REG|NO)|COMPANY\s*(REG|NO)|REG\.?\s*NO|GST\s*(REG|ID|NO))", re.I)
_TOTAL_KEY = re.compile(r"\b(TOTAL|AMOUNT DUE|NETT|GRAND|ROUNDED|ROUNDING|AMOUNT)\b", re.I)
_EXCLUDE_KEY = re.compile(r"\b(SUB ?-?TOTAL|TAX|QTY|CHANGE|DISCOUNT|SERVICE|ITEM|EXCL|CASH|TENDER|PAID|SAVING|"
                          r"ADJ|ADJUSTMENT)\b", re.I)


def extract(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    head = lines[:12]
    company_idx = next((i for i, ln in enumerate(head) if _COMPANY_HINT.search(ln) and not _REGISTRATION.search(ln)), 0)
    company = lines[company_idx] if lines else ""

    address_lines = []
    for ln in lines[company_idx + 1: company_idx + 9]:
        if _NOT_ADDRESS.search(ln):
            if address_lines:
                break
            continue
        if _ADDRESS_HINT.search(ln) or (address_lines and not re.search(r"\d+\.\d{2}", ln)):
            address_lines.append(ln)
        elif address_lines:
            break
        if len(address_lines) == 4:
            break

    date = next((d for d in map(parse_date, lines) if d), None)

    # Total : parmi les montants des lignes « total » (hors espèces, rendu, remise...), le plus grand,
    # car le total TTC est supérieur au sous-total et à la taxe. Le montant peut être sur la ligne suivante.
    candidates = []
    for i, ln in enumerate(lines):
        if _TOTAL_KEY.search(ln) and not _EXCLUDE_KEY.search(ln):
            amount = parse_amount(ln)
            if amount is None and i + 1 < len(lines) and not re.search(r"[A-Za-z]{3}", lines[i + 1]):
                amount = parse_amount(lines[i + 1])
            if amount is not None:
                candidates.append(amount)
    if candidates:
        total = max(candidates)
    else:  # à défaut, le plus grand montant du reçu
        amounts = [a for a in map(parse_amount, lines) if a is not None]
        total = max(amounts) if amounts else None
    return {"company": company, "address": " ".join(address_lines),
            "date": date.isoformat() if date else None, "total": total}
