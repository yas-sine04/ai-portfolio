"""Extraire un reçu depuis un fichier texte (OCR) et afficher le JSON validé.

Usage : python -m extract.cli recu.txt [--mode grammar|prompt|rules]
        cat recu.txt | python -m extract.cli -
"""
from __future__ import annotations

import argparse
import json
import sys

from . import baseline
from .llm_extract import extract


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path", help="fichier texte OCR, ou - pour l'entrée standard")
    p.add_argument("--mode", choices=["grammar", "prompt", "rules"], default="grammar")
    a = p.parse_args(argv)
    text = sys.stdin.read() if a.path == "-" else open(a.path, encoding="utf-8").read()
    if a.mode == "rules":
        print(json.dumps(baseline.extract(text), ensure_ascii=False, indent=2))
        return 0
    from rag.llm import OpenAICompatibleLLM
    r = extract(OpenAICompatibleLLM(), text, a.mode)
    out = r.to_dict()
    print(json.dumps(out["pred"], ensure_ascii=False, indent=2))
    print(f"# {'valide' if out['valid'] else 'INVALIDE'} · {r.attempts} tentative(s) · {r.latency_s:.1f} s",
          file=sys.stderr)
    return 0 if out["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
