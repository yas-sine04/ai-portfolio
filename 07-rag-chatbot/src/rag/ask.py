"""Pose une question en ligne de commande.

Usage : python -m rag.ask "Quelle est la durée du préavis de démission ?"
"""
from __future__ import annotations

import sys

from .service import default_pipeline


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Question : ")
    a = default_pipeline().ask(question)
    print(f"\n{a.text}\n")
    for s in a.sources:
        mark = "*" if s.number in a.cited else " "
        print(f" {mark}[{s.number}] {s.title} ({s.score:.3f})\n      {s.url}")
    print(f"\n{a.timings} | {a.usage}")
    default_pipeline().retriever.store.close()


if __name__ == "__main__":
    main()
