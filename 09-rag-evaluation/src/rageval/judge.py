"""LLM juge : fidélité au contexte et exactitude par rapport à la réponse de référence.

Deux appels par réponse, à température 0, sortie JSON :
  1. FIDÉLITÉ — la réponse est découpée en affirmations (phrases) ; le juge dit pour chacune si
     les extraits fournis la soutiennent. Score = part d'affirmations soutenues.
  2. EXACTITUDE et PERTINENCE — le juge compare la réponse à la réponse de référence
     (correct / partiel / incorrect) et dit si elle traite la question posée.
Un refus (« Je ne sais pas… ») n'est pas jugé : il est compté à part.

Usage : python -m rageval.judge   (reprenable, écrit data/judgments.jsonl)
        python -m rageval.judge --recheck-claims   (après un changement du découpage en affirmations)
"""
from __future__ import annotations

import json
import re

from rag.llm import OpenAICompatibleLLM
from rag.pipeline import is_refusal

from .config import ANSWERS_PATH, JUDGMENTS_PATH
from .generate import load_jsonl

FAITHFULNESS_PROMPT = """Tu vérifies si des affirmations sont soutenues par des extraits de documents.

EXTRAITS :
{context}

AFFIRMATIONS :
{claims}

Pour chaque affirmation, réponds true si les extraits la soutiennent (explicitement ou par une
reformulation fidèle), false si elle est absente des extraits, contredite ou déformée (chiffre,
délai ou condition différents). N'utilise pas tes connaissances personnelles.
Réponds uniquement en JSON : {{"verdicts": [{{"n": 1, "soutenue": true}}, ...]}}"""

CORRECTNESS_PROMPT = """Tu évalues la réponse d'un assistant à une question sur le droit du travail.

QUESTION : {question}
RÉPONSE DE RÉFÉRENCE : {reference}
RÉPONSE À ÉVALUER : {answer}

Critères :
- "correct" : contient l'information essentielle de la référence, sans erreur ;
- "partiel" : en partie juste mais incomplète, imprécise, ou mêlée d'éléments hors sujet ;
- "incorrect" : contredit la référence, se trompe sur l'essentiel ou ne répond pas.
Indique aussi si la réponse traite bien la question posée ("oui", "partiellement" ou "non").
Réponds uniquement en JSON : {{"verdict": "correct|partiel|incorrect", "pertinence": "oui|partiellement|non",
"justification": "une phrase"}}"""

VERDICTS = ("correct", "partiel", "incorrect")
_CIT = re.compile(r"\s*\[\d+\]")
# Fin de phrase : ponctuation forte suivie d'un espace et d'une majuscule (ou retour à la ligne).
_SENT_END = re.compile(r"[\.\?!]\s+(?=[A-ZÀ-ÖØ-Þ«\"(])|\n+")
# Pas une fin de phrase : initiale d'un article de code (« L. 1234-5 », « R. », « D. ») ou abréviation.
_ABBREV = re.compile(r"(?:\b[A-Z]|\bart|\bArt|\bcf|\bp|\bM|\bMme|\bn°|\betc)\.\s+$")


def _sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        if m.group(0).startswith("\n") or not _ABBREV.search(text[start:m.end()]):
            out.append(text[start:m.start() + (0 if m.group(0).startswith("\n") else 1)])
            start = m.end()
    out.append(text[start:])
    return out


def split_claims(answer: str, min_len: int = 15) -> list[str]:
    """Découpe une réponse en affirmations vérifiables : phrases sans marqueurs de citation."""
    text = _CIT.sub("", answer)
    claims = []
    for s in _sentences(text):
        s = s.strip(" -•*\t")
        if len(s) >= min_len:
            claims.append(s)
    return claims


def parse_json_object(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def format_contexts(contexts: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['title']}\n{c['text']}" for i, c in enumerate(contexts, start=1))


def judge_faithfulness(llm, answer: str, contexts: list[dict]) -> dict:
    claims = split_claims(answer)
    if not claims:
        return {"claims": [], "supported": [], "faithfulness": None}
    prompt = FAITHFULNESS_PROMPT.format(context=format_contexts(contexts),
                                        claims="\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)))
    for _ in range(2):  # une nouvelle tentative si le JSON est invalide
        d = parse_json_object(llm.chat([{"role": "user", "content": prompt}], max_tokens=300).text)
        if d and isinstance(d.get("verdicts"), list):
            by_n = {int(v["n"]): bool(v.get("soutenue")) for v in d["verdicts"]
                    if isinstance(v, dict) and str(v.get("n", "")).isdigit()}
            if all(i in by_n for i in range(1, len(claims) + 1)):
                supported = [by_n[i] for i in range(1, len(claims) + 1)]
                return {"claims": claims, "supported": supported, "faithfulness": sum(supported) / len(claims)}
    return {"claims": claims, "supported": None, "faithfulness": None, "error": "json"}


def judge_correctness(llm, question: str, reference: str, answer: str) -> dict:
    prompt = CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)
    for _ in range(2):
        d = parse_json_object(llm.chat([{"role": "user", "content": prompt}], max_tokens=200).text)
        if d and d.get("verdict") in VERDICTS:
            return {"verdict": d["verdict"], "relevance": d.get("pertinence", "?"),
                    "justification": d.get("justification", "")}
    return {"verdict": None, "relevance": None, "error": "json"}


def judge_row(llm, row: dict) -> dict:
    out = {"system": row["system"], "qid": row["qid"]}
    if is_refusal(row["answer"]):
        return {**out, "verdict": "refus", "relevance": "non", "faithfulness": None, "claims": [], "supported": []}
    return {**out, **judge_correctness(llm, row["question"], row["reference"], row["answer"]),
            **judge_faithfulness(llm, row["answer"], row["contexts"])}


def main() -> None:
    llm = OpenAICompatibleLLM()
    done = {(r["system"], r["qid"]) for r in load_jsonl(JUDGMENTS_PATH)}
    for row in load_jsonl(ANSWERS_PATH):
        if (row["system"], row["qid"]) in done:
            continue
        j = judge_row(llm, row)
        with JUDGMENTS_PATH.open("a") as f:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
        print(f"[{row['system']}] {row['qid']} {j['verdict']:9s} fidélité={j.get('faithfulness')}", flush=True)


def recheck_claims() -> None:
    """Rejuge la fidélité des réponses dont le découpage en affirmations a changé (ou en erreur JSON).

    Le verdict d'exactitude ne dépend pas du découpage : il est conservé.
    """
    llm = OpenAICompatibleLLM()
    answers = {(r["system"], r["qid"]): r for r in load_jsonl(ANSWERS_PATH)}
    rows = load_jsonl(JUDGMENTS_PATH)
    for j in rows:
        a = answers[(j["system"], j["qid"])]
        if j["verdict"] == "refus" or (split_claims(a["answer"]) == j["claims"] and j.get("faithfulness") is not None):
            continue
        j.pop("error", None)
        j.update(judge_faithfulness(llm, a["answer"], a["contexts"]))
        print(f"[{j['system']}] {j['qid']} fidélité rejugée={j.get('faithfulness')}", flush=True)
    JUDGMENTS_PATH.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in rows))


if __name__ == "__main__":
    import sys
    recheck_claims() if "--recheck-claims" in sys.argv else main()
