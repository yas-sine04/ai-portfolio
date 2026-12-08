"""Analyse des erreurs sur le test : quelle part des erreurs tient à une convention d'étiquetage ?

Diagnostic, pas une métrique officielle (la notation reste stricte) :
  - raison sociale : la vérité terrain SROIE inclut parfois le numéro d'immatriculation entre
    parenthèses (« AEON CO. (M) BHD. (126926-H) »). On compte les erreurs qui disparaissent quand
    on retire ce numéro des deux côtés ;
  - total : on sépare les écarts d'arrondi (≤ 0,05 : arrondi malaisien aux 5 sen) des confusions de
    montant (sous-total, espèces, autre ligne).
Usage : python -m extract.errors   (lit les prédictions en cache, écrit reports/errors_test.json)
"""
from __future__ import annotations

import json
import re

from .config import CACHE_DIR, REPORTS_DIR
from .data import load_samples, split
from .normalize import field_match, norm_text

REG_NUMBER = re.compile(r"\(\s*[0-9]{3,}[\s-]*[A-Z]?\s*\)|\b[0-9]{5,}-[A-Z]\b")


def strip_reg_number(s: str | None) -> str:
    return norm_text(REG_NUMBER.sub(" ", (s or "").upper()))


def analyze(samples, preds: dict) -> dict:
    company_err = company_reg_only = 0
    total_err = total_rounding = 0
    examples = []
    for s in samples:
        p = preds[s.sid]
        if not field_match("company", p.get("company"), s.gold["company"]):
            company_err += 1
            if strip_reg_number(p.get("company")) == strip_reg_number(s.gold["company"]):
                company_reg_only += 1
            elif len(examples) < 5:
                examples.append({"sid": s.sid, "gold": s.gold["company"], "pred": p.get("company")})
        g = s.gold["total"]
        if g is not None and not field_match("total", p.get("total"), g):
            total_err += 1
            try:
                if abs(float(p.get("total")) - g) <= 0.05 + 1e-9:
                    total_rounding += 1
            except (TypeError, ValueError):
                pass
    n = len(samples)
    return {"n": n,
            "company_errors": company_err, "company_errors_reg_number_only": company_reg_only,
            "company_acc_ignoring_reg_number": round((n - company_err + company_reg_only) / n, 4),
            "total_errors": total_err, "total_errors_rounding": total_rounding,
            "company_other_error_examples": examples}


def main(split_name: str = "test") -> dict:
    samples = split(load_samples())[split_name]
    out = {}
    for method in ("rules", "prompt", "grammar"):
        path = CACHE_DIR / f"{method}_{split_name}.jsonl"
        if not path.exists():
            continue
        preds = {r["sid"]: r["pred"] or {} for r in map(json.loads, path.open())}
        out[method] = analyze(samples, preds)
    (REPORTS_DIR / f"errors_{split_name}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({m: {k: v for k, v in r.items() if k != "company_other_error_examples"}
                      for m, r in out.items()}, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
