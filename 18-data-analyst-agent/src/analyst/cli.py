"""analyst <base.sqlite|fichier.csv> "question" : réponse en ligne de commande."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pose une question en langage naturel à une base SQLite ou un CSV.")
    ap.add_argument("source", type=Path, help="base SQLite ou fichier CSV")
    ap.add_argument("question")
    ap.add_argument("--precision", default="", help="précision métier (définition d'un indicateur…)")
    ap.add_argument("--sans-explication", action="store_true")
    a = ap.parse_args(argv)
    if not a.source.exists():
        print(f"Introuvable : {a.source}", file=sys.stderr)
        return 2
    from .service import Catalog

    if a.source.suffix.lower() == ".csv":
        import tempfile
        cat = Catalog(Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()))
        db_id = cat.upload_csv(a.source.name, a.source.read_bytes())
    else:
        db_id = a.source.stem
        cat = Catalog(Path("/nonexistent"), Path("/nonexistent"), extra={db_id: a.source})
    r = cat.ask(db_id, a.question, a.precision, explain=not a.sans_explication)
    print(f"SQL : {r['sql']}\n")
    if not r["ok"]:
        print(f"Échec : {r['error']}", file=sys.stderr)
        return 1
    print(" | ".join(r["columns"]))
    for row in r["rows"][:20]:
        print(" | ".join("∅" if v is None else str(v) for v in row))
    if r["n_rows"] > 20:
        print(f"… ({r['n_rows']} lignes)")
    if r["answer"]:
        print(f"\n{r['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
