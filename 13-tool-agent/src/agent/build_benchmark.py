"""Construit data/benchmark.jsonl (TEST) et data/dev.jsonl (DEV) à partir de benchmark_spec.

Les vérités terrain sont calculées, jamais saisies à la main quand elles peuvent l'être :
- calcul : évaluation de l'expression Python ;
- sql : exécution de la requête de référence sur la base DuckDB ;
- wikipedia : la phrase-preuve doit figurer dans le texte de la révision lue (sinon échec), et le
  numéro de révision est enregistré dans `source`.

Lancer : python -m agent.build_benchmark   (en ligne la première fois ; ensuite le cache suffit)
"""
from __future__ import annotations

import json

import duckdb

from .benchmark_spec import DEV, TEST
from .config import BENCHMARK, DATA_DIR
from .data import ensure_db
from .tools.wikipedia import WikipediaClient

DEV_FILE = DATA_DIR / "dev.jsonl"


def _evidence_map(specs: list[dict]) -> dict[str, str]:
    ev = {}
    for s in TEST + DEV:
        if "page" in s:
            ev[s["page"]] = s["evidence"]
        ev.update(s.get("evidence_pages", {}))
    return ev


def build(specs: list[dict], con, wiki: WikipediaClient) -> list[dict]:
    evidence = _evidence_map(specs)
    rows = []
    for s in specs:
        row = {"id": s["id"], "category": s["category"], "question": s["question"], "tol": s.get("tol", 0.01)}
        source, tools = {}, []
        if "sql_expr" in s:   # multi : requêtes SQL puis calcul
            vals = [con.execute(q).fetchone()[0] for q in s["sql_expr"]]
            gold = eval(s["expr"].format(*vals))
            source["sql"], tools = s["sql_expr"], ["sql_requete", "calculatrice"]
        elif "sql" in s:
            gold = con.execute(s["sql"]).fetchone()[0]
            source["sql"], tools = s["sql"], ["sql_requete"]
        elif "expr" in s:
            gold = eval(s["expr"])
            source["expr"], tools = s["expr"], ["calculatrice"]
        else:
            gold = s.get("gold")
        pages = s.get("pages") or ([s["page"]] if "page" in s else [])
        if pages:
            source["wikipedia"] = []
            for title in pages:
                p = wiki.page(title)
                ev = evidence[title]
                if ev not in p["text"]:
                    raise SystemExit(f"{s['id']} : preuve « {ev} » absente de l'article {title} (rév. {p['revid']})")
                source["wikipedia"].append({"title": p["title"], "revid": p["revid"], "evidence": ev})
            tools = ["wikipedia_lire"] + (["calculatrice"] if s["category"] == "multi" else [])
        if "aliases" in s or isinstance(gold, str):
            row["answer_type"] = "text"
            aliases = list(s.get("aliases", []))
            if isinstance(gold, str) and gold.lower() not in aliases:
                aliases.insert(0, gold.lower())
            row["gold"] = aliases
        else:
            row["answer_type"] = "number"
            row["gold"] = round(float(gold), 6)
        row["expected_tools"], row["source"] = tools, source
        rows.append(row)
    return rows


def main():
    con = duckdb.connect(str(ensure_db()), read_only=True)
    wiki = WikipediaClient()
    for specs, path in ((TEST, BENCHMARK), (DEV, DEV_FILE)):
        rows = build(specs, con, wiki)
        assert len({r["id"] for r in rows}) == len(rows)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{path.name} : {len(rows)} questions")
        for r in rows:
            print(f"  {r['id']:4} {r['category']:9} gold={r['gold']}")


if __name__ == "__main__":
    main()
