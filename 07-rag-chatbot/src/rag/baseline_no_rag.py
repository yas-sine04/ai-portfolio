"""Baseline : le même LLM interrogé SANS récupération de documents.

Sert à mesurer ce qu'apporte le RAG (exactitude, refus hors périmètre, sources vérifiables).
Usage : python -m rag.baseline_no_rag   → reports/baseline_no_rag.json
"""
from __future__ import annotations

import json

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, PROJECT_DIR, REPORTS_DIR
from .llm import OpenAICompatibleLLM

SYSTEM = ("Tu es un assistant spécialisé en droit du travail français. Réponds en français, en 5 phrases "
          "maximum. Si tu ne sais pas ou si la question sort du droit du travail, réponds exactement : "
          "« Je ne sais pas : les documents disponibles ne couvrent pas cette question. »")


def main() -> list[dict]:
    llm = OpenAICompatibleLLM(LLM_BASE_URL, LLM_MODEL, LLM_API_KEY)
    rows = []
    for q in json.loads((PROJECT_DIR / "data" / "demo_questions.json").read_text()):
        r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["question"]}],
                     max_tokens=350)
        rows.append({"question": q["question"], "in_scope": q["expected_doc"] is not None, "answer": r.text,
                     "latency_s": round(r.latency_s, 2), "completion_tokens": r.completion_tokens})
        print(f"{r.latency_s:5.1f}s | {q['question']}\n    {r.text[:160]!r}")
    (REPORTS_DIR / "baseline_no_rag.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    return rows


if __name__ == "__main__":
    main()
