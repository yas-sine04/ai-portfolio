"""Génération d'un jeu de questions annotées pour évaluer la récupération.

Pour chaque fiche tirée au hasard, on choisit un passage (~400-800 caractères, frontières de
paragraphes) et on demande au LLM une question à laquelle CE passage répond, formulée comme un
salarié le ferait (sans recopier le texte, pour ne pas avantager artificiellement la recherche
lexicale). La vérité terrain est la position exacte du passage dans le document : elle est
indépendante de toute stratégie de découpage.

Usage : python -m advrag.questions --n 150
"""
from __future__ import annotations

import argparse
import json
import random
import re

from rag.corpus import load_documents
from rag.llm import OpenAICompatibleLLM

from .config import QUESTIONS_PATH, SEED
from .retrievers import tokenize

PROMPT = """Voici un extrait d'une fiche officielle sur le droit du travail ({title}).

EXTRAIT :
{passage}

Écris UNE question précise qu'un salarié ou un employeur pourrait poser et dont la réponse se trouve
dans cet extrait. Contraintes :
- formule-la avec tes propres mots, comme dans une conversation, sans recopier les phrases de l'extrait ;
- la question doit être compréhensible seule (ne dis pas « selon l'extrait » ni « dans ce texte ») ;
- donne aussi la réponse courte (1 à 2 phrases) tirée de l'extrait.
Réponds uniquement en JSON : {{"question": "...", "answer": "..."}}"""


def pick_passage(text: str, rng: random.Random, lo: int = 400, hi: int = 800) -> tuple[int, int] | None:
    """Groupe de paragraphes consécutifs de lo à hi caractères, hors tout début de document."""
    paras = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)]
    starts = list(range(1, len(paras))) or [0]
    rng.shuffle(starts)
    for i in starts:
        s, e = paras[i][0], paras[i][1]
        j = i
        while e - s < lo and j + 1 < len(paras):
            j += 1
            e = paras[j][1]
        if lo <= e - s <= hi:
            return s, e
    return None


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d.get("question"), str) and isinstance(d.get("answer"), str) else None


def lexical_overlap(question: str, passage: str) -> float:
    """Part des mots (hors mots vides) de la question présents dans le passage."""
    q, p = set(tokenize(question)), set(tokenize(passage))
    return len(q & p) / len(q) if q else 0.0


def generate(n: int, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    docs = [d for d in load_documents() if len(d.text) > 1500]
    rng.shuffle(docs)
    llm = OpenAICompatibleLLM()
    out = []
    for d in docs:
        if len(out) >= n:
            break
        span = pick_passage(d.text, rng)
        if span is None:
            continue
        passage = d.text[span[0]:span[1]]
        r = llm.chat([{"role": "user", "content": PROMPT.format(title=d.title, passage=passage)}],
                     max_tokens=200, temperature=0.3)
        q = parse_json(r.text)
        if q is None or len(q["question"]) < 15 or not q["question"].strip().endswith("?"):
            continue
        out.append({"qid": f"q{len(out):03d}", "question": q["question"].strip(), "answer": q["answer"].strip(),
                    "doc_id": d.doc_id, "title": d.title, "url": d.url, "start": span[0], "end": span[1],
                    "passage": passage, "lexical_overlap": round(lexical_overlap(q["question"], passage), 3),
                    "reviewed": False, "keep": True})
        print(f"{len(out):3d} [{out[-1]['lexical_overlap']:.2f}] {q['question']}", flush=True)
        QUESTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        QUESTIONS_PATH.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out))
    return out


def load_questions(only_kept: bool = True) -> list[dict]:
    qs = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines()]
    return [q for q in qs if q["keep"]] if only_kept else qs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=150)
    generate(p.parse_args().n)
