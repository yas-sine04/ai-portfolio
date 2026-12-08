"""Test de non-régression de bout en bout, contre le vrai système (LLM compris).

Rejoue les 15 questions écrites à la main du projet 07 (12 dans le périmètre, 3 hors périmètre) et
vérifie des seuils minimaux. Code de sortie 1 si un seuil n'est pas atteint : à lancer avant chaque
mise en production (changement de modèle, de prompt, de découpage ou d'index).

Usage : python -m docassist.regression
"""
from __future__ import annotations

import json
import statistics
import sys

from .config import PROJECT_DIR, REPO_DIR

QUESTIONS = REPO_DIR / "07-rag-chatbot" / "data" / "demo_questions.json"
THRESHOLDS = {"hit_at_k": 0.90, "refusal_out_of_scope": 1.0, "cited_when_answered": 0.90, "answered_in_scope": 0.75}


def run(engine) -> dict:
    rows = []
    for q in json.loads(QUESTIONS.read_text()):
        out = engine.ask(q["question"])
        docs = [s["url"] for s in out["sources"]]
        doc_ids = [c.doc_id for c in engine.retriever.last] if hasattr(engine.retriever, "last") else []
        rows.append({"question": q["question"], "in_scope": q["expected_doc"] is not None,
                     "hit": q["expected_doc"] in doc_ids if q["expected_doc"] else None,
                     "refused": out["refused"], "cited": out["cited"], "total_ms": out["usage"]["total_ms"],
                     "answer": out["answer"], "sources": docs})
        print(f"{'refus' if out['refused'] else 'cite ' + str(out['cited']):12s} "
              f"{out['usage']['total_ms'] / 1000:5.1f}s | {q['question']}", flush=True)
    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    answered = [r for r in ins if not r["refused"]]
    metrics = {"hit_at_k": sum(r["hit"] for r in ins) / len(ins),
               "answered_in_scope": len(answered) / len(ins),
               "cited_when_answered": sum(bool(r["cited"]) for r in answered) / max(1, len(answered)),
               "refusal_out_of_scope": sum(r["refused"] for r in outs) / len(outs),
               "latency_p50_s": statistics.median(r["total_ms"] for r in rows) / 1000}
    failures = [k for k, v in THRESHOLDS.items() if metrics[k] < v]
    return {"retriever": engine.spec, "metrics": metrics, "thresholds": THRESHOLDS, "failures": failures,
            "rows": rows}


def main() -> int:
    from .api import build_default_engine
    report = run(build_default_engine())
    (PROJECT_DIR / "reports").mkdir(exist_ok=True)
    (PROJECT_DIR / "reports" / "regression.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["metrics"], indent=2))
    print("ÉCHEC : " + ", ".join(report["failures"]) if report["failures"] else "Tous les seuils sont respectés.")
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
