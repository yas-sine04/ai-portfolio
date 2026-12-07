"""Relecture interactive des questions générées : garder ou écarter chaque question.

Pour chaque question non relue, affiche le passage source, la question et la réponse proposée.
Critères pour garder une question :
  1. le passage permet bien d'y répondre (sinon la vérité terrain est fausse) ;
  2. elle est compréhensible seule (pas de « dans ce texte », pas d'acronyme non défini) ;
  3. elle ressemble à une vraie question d'utilisateur.

Usage : python -m advrag.review --reviewer "Prénom Nom"
        python -m advrag.review --reviewer "Prénom Nom" --all   # relire aussi les questions déjà relues
"""
from __future__ import annotations

import argparse
import json
import textwrap

from .config import QUESTIONS_PATH


def save(qs: list[dict]) -> None:
    QUESTIONS_PATH.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in qs))


def main(reviewer: str, review_all: bool = False) -> None:
    qs = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines()]
    todo = [q for q in qs if review_all or not q["reviewed"]]
    print(f"{len(todo)} question(s) à relire sur {len(qs)}.  [o] garder  [n] écarter  [q] quitter\n")
    for i, q in enumerate(todo, 1):
        print("=" * 100)
        print(f"{i}/{len(todo)}  {q['qid']}  ·  {q['title']}\n")
        print(textwrap.indent(textwrap.fill(q["passage"], 98, replace_whitespace=False), "  │ "))
        print(f"\n  QUESTION : {q['question']}\n  RÉPONSE  : {q['answer']}")
        if q["reviewed"]:
            print(f"  (déjà relue par {q.get('reviewer', '?')} : {'gardée' if q['keep'] else 'écartée'})")
        choice = ""
        while choice not in {"o", "n", "q"}:
            choice = input("  Garder ? [o/n/q] ").strip().lower()
        if choice == "q":
            break
        q.update(reviewed=True, keep=choice == "o", reviewer=reviewer)
        if choice == "n":
            q["reject_reason"] = input("  Raison (facultatif) : ").strip()
        save(qs)
    kept = sum(q["keep"] for q in qs if q["reviewed"])
    print(f"\n{sum(q['reviewed'] for q in qs)} relues, {kept} gardées.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reviewer", required=True)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    main(a.reviewer, a.all)
