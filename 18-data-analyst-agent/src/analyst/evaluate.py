"""Évaluation sur BIRD Mini-Dev (SQLite, 500 questions, 11 bases) : exactitude d'exécution (EX).

python -m analyst.evaluate split                       # dev (99) / test (401), stratifié par base, graine 0
python -m analyst.evaluate subset                      # test_eval : 160 questions du test (base × difficulté)
python -m analyst.evaluate run --split dev --system agent
python -m analyst.evaluate derive --split dev          # agent_sans_correction, déduit du 1er essai
python -m analyst.evaluate report --split test_eval

EX (métrique officielle de BIRD) : la requête prédite est juste si l'ensemble de ses lignes de résultat est
égal à celui de la requête de référence. Une erreur, un refus ou un dépassement de délai comptent faux.

Systèmes :
- officiel        : le prompt de référence publié par BIRD, envoyé tel quel (schéma annoté, indice, consignes,
                    raisonnement pas à pas), une seule tentative ;
- agent           : même schéma officiel + valeurs de la base citées dans la question + validation + exécution
                    + correction (jusqu'à 3 appels) ;
- agent_sans_valeurs, agent_sans_correction : ablations (dev seulement) ; la seconde réutilise le 1er essai
  de l'agent (température nulle : c'est le même appel).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

from . import db, guard
from .agent import Analyst
from .config import BIRD_DIR, BIRD_QUESTIONS, DB_DIR, REPORTS_DIR, RUNS_DIR
from .llm import LLM
from .schema import ValueIndex

SPLIT = Path(__file__).resolve().parents[2] / "data" / "split.json"
INDEX_DIR = Path(__file__).resolve().parents[2] / "data" / "value_index"
N_DEV = 100
EVAL_TIMEOUT_S = 30.0
OFFICIAL_MAX_TOKENS = 1500     # plus long prompt officiel : ~5 150 jetons ; contexte du serveur : 8 192
N_TEST_EVAL = 160              # sous-ensemble de test évalué (401 questions × 2 systèmes ≈ 19 h sur CPU, mesuré)
SYSTEMS = ["officiel", "agent", "agent_sans_valeurs", "agent_sans_correction", "agent_v2"]
RUN_SYSTEMS = ["officiel", "agent", "agent_sans_valeurs", "agent_v2"]   # le 4e se déduit du 1er essai de l'agent


def questions() -> dict[int, dict]:
    out = {}
    for line in BIRD_QUESTIONS.read_text().splitlines():
        d = json.loads(line)
        out[d["question_id"]] = d
    return out


def official_prompts() -> dict[int, str]:
    out = {}
    for line in (BIRD_DIR / "baseline_prompts_sqlite.jsonl").read_text().splitlines():
        d = json.loads(line)
        out[d["question_id"]] = d["prompt"]
    return out


def make_split(seed: int = 0) -> dict:
    """Dev stratifié par base (proportionnel), le reste en test. Fixé une fois, avant toute exécution."""
    qs = questions()
    by_db = defaultdict(list)
    for qid, d in sorted(qs.items()):
        by_db[d["db_id"]].append(qid)
    rng = random.Random(seed)
    dev = []
    for dbid, ids in sorted(by_db.items()):
        k = round(N_DEV * len(ids) / len(qs))
        dev += rng.sample(ids, k)
    dev = sorted(dev)
    split = {"seed": seed, "dev": dev, "test": sorted(set(qs) - set(dev))}
    SPLIT.write_text(json.dumps(split))
    print(f"dev {len(dev)}, test {len(split['test'])}")
    return split


def make_test_subset(n: int = N_TEST_EVAL, seed: int = 0) -> list[int]:
    """Sous-ensemble du test stratifié par base × difficulté (répartition proportionnelle, plus forts restes).

    Tiré une fois, avant toute exécution sur le test, et enregistré dans split.json (clé test_eval).
    """
    split = json.loads(SPLIT.read_text())
    qs = questions()
    strata = defaultdict(list)
    for qid in split["test"]:
        strata[(qs[qid]["db_id"], qs[qid]["difficulty"])].append(qid)
    total = len(split["test"])
    quota = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(seed)
    sub = sorted(i for k in sorted(strata) for i in rng.sample(sorted(strata[k]), alloc[k]))
    split["test_eval"] = sub
    SPLIT.write_text(json.dumps(split))
    print(f"test_eval : {len(sub)} questions sur {total}")
    return sub


def db_path(db_id: str) -> Path:
    return DB_DIR / db_id / f"{db_id}.sqlite"


def value_index(db_id: str, an_con, schema) -> ValueIndex:
    p = INDEX_DIR / f"{db_id}.json"
    if p.exists():
        return ValueIndex.load(p)
    vi = ValueIndex.build(an_con, schema)
    vi.save(p)
    return vi


def same_result(pred_rows, gold_rows) -> bool:
    return set(map(tuple, pred_rows)) == set(map(tuple, gold_rows))


_gold_cache: dict[int, list] = {}


def gold_rows(q: dict, con) -> list:
    if q["question_id"] not in _gold_cache:
        _gold_cache[q["question_id"]] = db.execute(con, q["SQL"], timeout_s=120, max_rows=10**7).rows
    return _gold_cache[q["question_id"]]


def run(split_name: str, system: str, limit: int | None = None) -> None:
    split = json.loads(SPLIT.read_text())
    qs = questions()
    ids = sorted(split[split_name], key=lambda i: (qs[i]["db_id"], i))   # par base : le cache du préfixe sert
    if limit:
        ids = ids[:limit]
    out_dir = RUNS_DIR / split_name / system
    out_dir.mkdir(parents=True, exist_ok=True)
    schemas = json.loads((BIRD_DIR / "schemas_sqlite.json").read_text())
    prompts = official_prompts() if system == "officiel" else None
    llm = LLM()
    cons: dict[str, object] = {}
    agents: dict[str, Analyst] = {}
    for qid in ids:
        path = out_dir / f"{qid}.json"
        if path.exists():
            continue
        q = qs[qid]
        t0 = time.perf_counter()
        if system == "officiel":
            if q["db_id"] not in cons:
                cons[q["db_id"]] = db.connect(db_path(q["db_id"]))
            con = cons[q["db_id"]]
            rec, rows, err = run_official(llm, con, prompts[qid])
        else:
            if q["db_id"] not in agents:
                agents[q["db_id"]] = make_agent(system, q["db_id"], llm, schemas[q["db_id"]])
            a = agents[q["db_id"]]
            con = a.con
            rec, rows, err = run_agent(a, q)
        gold = gold_rows(q, con)
        rec.update({"question_id": qid, "db_id": q["db_id"], "difficulty": q["difficulty"], "error": err,
                    "correct": rows is not None and same_result(rows, gold),
                    "n_rows": None if rows is None else len(rows), "latency_s": time.perf_counter() - t0})
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        print(f"{system} {qid:3d} {q['db_id']:24s} {'OK ' if rec['correct'] else 'NON'} "
              f"{rec['attempts']} essai(s) {rec['latency_s']:.0f} s {('· ' + err[:60]) if err else ''}", flush=True)


def run_official(llm: LLM, con, prompt: str):
    """Référence BIRD : prompt officiel tel quel, une tentative ; la validation ne sert qu'à la sécurité."""
    # Le prompt officiel demande un raisonnement pas à pas : budget plus large pour ne pas le couper.
    c = llm.chat([{"role": "user", "content": prompt}], max_tokens=OFFICIAL_MAX_TOKENS)
    sql = guard.extract_sql(c.text)
    rec = {"sql": sql, "raw": c.text, "llm_calls": 1, "prompt_tokens": c.prompt_tokens,
           "completion_tokens": c.completion_tokens, "attempts": 1, "values": [],
           "finish_reason": c.finish_reason}
    try:
        guard.check(sql)
        return rec, db.execute(con, sql, timeout_s=EVAL_TIMEOUT_S, max_rows=10**6).rows, ""
    except (guard.GuardError, db.QueryError) as e:
        return rec, None, str(e)


def make_agent(system: str, db_id: str, llm: LLM, schema_text: str) -> Analyst:
    a = Analyst(db_path(db_id), db_id, llm, schema_text=schema_text, use_values=False,
                max_attempts=1 if system == "agent_sans_correction" else 3,
                prompt_version="v2" if system == "agent_v2" else "v1")
    if system != "agent_sans_valeurs":
        a.index, a.use_values = value_index(db_id, a.con, a.schema), True
    return a


def run_agent(a: Analyst, q: dict):
    ans = a.ask(q["question"], q.get("evidence", ""))
    rec = {"sql": ans.sql, "raw": ans.attempts[-1].raw if ans.attempts else "", "llm_calls": ans.llm_calls,
           "prompt_tokens": ans.prompt_tokens, "completion_tokens": ans.completion_tokens,
           "attempts": len(ans.attempts), "values": [list(v) for v in ans.values],
           "trace": [{"sql": t.sql, "error": t.error, "n_rows": t.n_rows} for t in ans.attempts]}
    if not ans.sql or ans.error:
        return rec, None, ans.error
    try:   # ré-exécution sans plafond de lignes pour la comparaison
        return rec, db.execute(a.con, ans.sql, timeout_s=EVAL_TIMEOUT_S, max_rows=10**6).rows, ""
    except db.QueryError as e:
        return rec, None, str(e)


def derive_first_attempt(split_name: str) -> None:
    """agent_sans_correction = le 1er essai de l'agent, ré-exécuté et noté.

    Avec une température nulle, l'agent limité à un essai enverrait exactement le même premier appel : on
    réutilise donc sa réponse au lieu de relancer le LLM.
    """
    qs = questions()
    src, out_dir = RUNS_DIR / split_name / "agent", RUNS_DIR / split_name / "agent_sans_correction"
    out_dir.mkdir(parents=True, exist_ok=True)
    cons: dict[str, object] = {}
    for p in sorted(src.glob("*.json")):
        r = json.loads(p.read_text())
        q = qs[r["question_id"]]
        if q["db_id"] not in cons:
            cons[q["db_id"]] = db.connect(db_path(q["db_id"]))
        con = cons[q["db_id"]]
        first = r["trace"][0] if r.get("trace") else {"sql": "", "error": "no attempt"}
        rows, err = None, first["error"]
        if not err:
            try:
                rows = db.execute(con, first["sql"], timeout_s=EVAL_TIMEOUT_S, max_rows=10**6).rows
            except db.QueryError as e:
                err = str(e)
        tokens = (r["prompt_tokens"], r["completion_tokens"]) if r["llm_calls"] == 1 else (None, None)
        rec = {"question_id": q["question_id"], "db_id": q["db_id"], "difficulty": q["difficulty"],
               "sql": first["sql"], "error": err, "attempts": 1, "llm_calls": 1, "values": r["values"],
               "prompt_tokens": tokens[0], "completion_tokens": tokens[1], "derived_from": "agent",
               "correct": rows is not None and same_result(rows, gold_rows(q, con)),
               "n_rows": None if rows is None else len(rows),
               # latence du 1er appel inconnue séparément : celle de l'agent quand il n'a fait qu'un essai
               "latency_s": r["latency_s"] if r["llm_calls"] == 1 else None}
        (out_dir / p.name).write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(f"{len(list(src.glob('*.json')))} réponses dérivées → {out_dir}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    from scipy.stats import binomtest
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"seul_premier": only_a, "seul_second": only_b, "p": float(p)}


def load_runs(split_name: str, system: str) -> dict[int, dict]:
    d = RUNS_DIR / split_name / system
    return {int(p.stem): json.loads(p.read_text()) for p in d.glob("*.json")} if d.exists() else {}


def report(split_name: str) -> dict:
    runs = {s: load_runs(split_name, s) for s in SYSTEMS}
    runs = {s: r for s, r in runs.items() if r}
    common = sorted(set.intersection(*(set(r) for r in runs.values()))) if runs else []
    out = {"split": split_name, "n": len(common), "systems": {}}
    for s, r in runs.items():
        recs = [r[i] for i in common]
        k = sum(x["correct"] for x in recs)
        by_diff, by_db = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for x in recs:
            by_diff[x["difficulty"]][0] += x["correct"]
            by_diff[x["difficulty"]][1] += 1
            by_db[x["db_id"]][0] += x["correct"]
            by_db[x["db_id"]][1] += 1
        errs = Counter("refus validation" if x["error"].startswith(("only", "forbidden", "unknown table", "SQL syntax", "empty"))
                       else "délai" if "timed out" in x["error"] else "erreur SQL" if x["error"] else
                       "vide" if x["n_rows"] == 0 else "faux" if not x["correct"] else "juste" for x in recs)
        lat = sorted(x["latency_s"] for x in recs if x["latency_s"] is not None) or [float("nan")]
        out["systems"][s] = {
            "ex": k / len(recs), "correct": k, "ci95": wilson(k, len(recs)),
            "by_difficulty": {d: f"{a}/{b}" for d, (a, b) in sorted(by_diff.items())},
            "by_db": {d: f"{a}/{b}" for d, (a, b) in sorted(by_db.items())},
            "issues": dict(errs), "latency_median_s": lat[len(lat) // 2],
            "llm_calls_mean": sum(x["llm_calls"] for x in recs) / len(recs),
            "corrected_by_retry": sum(x["correct"] and x.get("attempts", 1) > 1 for x in recs),
            "with_values": sum(bool(x.get("values")) for x in recs)}
    if "officiel" in runs and "agent" in runs:
        out["mcnemar_agent_vs_officiel"] = mcnemar([runs["agent"][i]["correct"] for i in common],
                                                   [runs["officiel"][i]["correct"] for i in common])
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"bird_{split_name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for s, r in out["systems"].items():
        print(f"{s:22s} EX {r['ex']:.3f} ({r['correct']}/{out['n']}) IC {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f} "
              f"{r['by_difficulty']} {r['issues']}")
    if "mcnemar_agent_vs_officiel" in out:
        print("McNemar agent vs officiel :", out["mcnemar_agent_vs_officiel"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "subset", "run", "derive", "report"])
    ap.add_argument("--split", choices=["dev", "test_eval"], default="dev")
    ap.add_argument("--system", choices=RUN_SYSTEMS, default="agent")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "split":
        make_split()
    elif a.cmd == "subset":
        make_test_subset()
    elif a.cmd == "run":
        run(a.split, a.system, a.limit)
    elif a.cmd == "derive":
        derive_first_attempt(a.split)
    else:
        report(a.split)


if __name__ == "__main__":
    main()
