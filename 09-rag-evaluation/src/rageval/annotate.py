"""Annotation de référence d'un échantillon de réponses, pour valider le LLM juge.

L'échantillon (graine fixe, réponses non refusées, moitié par système) est annoté SANS voir les
verdicts du juge. Pour chaque réponse : exactitude (correct / partiel / incorrect) par rapport à la
référence, et fidélité (toutes les affirmations sont-elles soutenues par les extraits ?).

Usage : python -m rageval.annotate --annotator "Prénom Nom"
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap

from rag.pipeline import is_refusal

from .config import ANNOTATIONS_PATH, ANSWERS_PATH, N_ANNOTATE, SEED
from .generate import load_jsonl


def sample_for_annotation(rows: list[dict], n: int = N_ANNOTATE, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    by_system: dict[str, list[dict]] = {}
    for r in rows:
        if not is_refusal(r["answer"]):
            by_system.setdefault(r["system"], []).append(r)
    out = []
    for system in sorted(by_system):
        pool = sorted(by_system[system], key=lambda r: r["qid"])
        out += rng.sample(pool, min(len(pool), n // len(by_system)))
    rng.shuffle(out)  # mélange des systèmes : l'annotateur ne sait pas lequel il lit
    return out


def ask(prompt: str, choices: dict[str, str]) -> str:
    c = ""
    while c not in choices:
        c = input(prompt).strip().lower()
    return choices[c]


def main(annotator: str) -> None:
    done = {(a["system"], a["qid"]) for a in load_jsonl(ANNOTATIONS_PATH)}
    todo = [r for r in sample_for_annotation(load_jsonl(ANSWERS_PATH)) if (r["system"], r["qid"]) not in done]
    print(f"{len(todo)} réponse(s) à annoter.")
    for i, r in enumerate(todo, 1):
        print("=" * 100, f"\n{i}/{len(todo)}  QUESTION : {r['question']}\n  RÉFÉRENCE : {r['reference']}\n")
        for j, c in enumerate(r["contexts"], 1):
            print(f"  [{j}] {c['title']}\n" + textwrap.indent(textwrap.fill(c["text"], 96), "      "))
        print(f"\n  RÉPONSE : {r['answer']}\n")
        verdict = ask("  Exactitude [c]orrect / [p]artiel / [i]ncorrect : ", {"c": "correct", "p": "partiel", "i": "incorrect"})
        faithful = ask("  Toutes les affirmations sont soutenues par les extraits ? [o/n] : ", {"o": True, "n": False})
        note = input("  Note (facultatif) : ").strip()
        with ANNOTATIONS_PATH.open("a") as f:
            f.write(json.dumps({"system": r["system"], "qid": r["qid"], "verdict": verdict, "faithful": faithful,
                                "note": note, "annotator": annotator}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--annotator", required=True)
    main(p.parse_args().annotator)
