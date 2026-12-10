"""Sensibilité de la référence au plafond de tokens (analyse a posteriori, ne change aucun chiffre principal).

Avec 1 500 tokens, quelques réponses du prompt officiel sont coupées au milieu de leur raisonnement. On les
rejoue ici, et elles seules, avec tout le contexte restant du serveur (8 192 tokens moins le prompt), pour
voir si la référence était pénalisée.

PYTHONPATH=src python scripts/sensibilite_budget.py      →  reports/sensibilite_budget.json
"""
from __future__ import annotations

import json

from analyst import db, guard
from analyst.config import REPORTS_DIR
from analyst.evaluate import EVAL_TIMEOUT_S, db_path, gold_rows, load_runs, official_prompts, questions, same_result
from analyst.llm import LLM

CONTEXT = 8192
MARGIN = 64
PARTIAL = REPORTS_DIR / "sensibilite_budget.partiel.json"


def main() -> None:
    qs, prompts = questions(), official_prompts()
    llm = LLM(timeout=3600.0)                      # une génération de 5 000 tokens dépasse 15 min sur CPU
    done = json.loads(PARTIAL.read_text()) if PARTIAL.exists() else {}   # reprise après interruption
    out = {}
    for split in ("dev", "test_eval"):
        cut = {qid: r for qid, r in load_runs(split, "officiel").items() if r.get("finish_reason") == "length"}
        rows = []
        for qid, r in sorted(cut.items()):
            q = qs[qid]
            if f"{split}/{qid}" in done:
                rows.append(done[f"{split}/{qid}"])
                continue
            budget = CONTEXT - r["prompt_tokens"] - MARGIN
            c = llm.chat([{"role": "user", "content": prompts[qid]}], max_tokens=budget)
            sql, ok, err = guard.extract_sql(c.text), False, ""
            con = db.connect(db_path(q["db_id"]))
            try:
                guard.check(sql)
                ok = same_result(db.execute(con, sql, timeout_s=EVAL_TIMEOUT_S, max_rows=10**6).rows,
                                 gold_rows(q, con))
            except (guard.GuardError, db.QueryError) as e:
                err = str(e)[:120]
            rows.append({"question_id": qid, "budget": budget, "completion_tokens": c.completion_tokens,
                         "finish_reason": c.finish_reason, "correct": ok, "error": err})
            done[f"{split}/{qid}"] = rows[-1]
            PARTIAL.write_text(json.dumps(done))
            print(split, rows[-1], flush=True)
        n_ok = sum(x["correct"] for x in rows)
        base = sum(r["correct"] for r in load_runs(split, "officiel").values())
        out[split] = {"coupees_a_1500": len(rows), "justes_avec_budget_max": n_ok,
                      "encore_coupees": sum(x["finish_reason"] == "length" for x in rows),
                      "ex_reference_1500": base, "ex_reference_si_budget_max": base + n_ok, "details": rows}
    (REPORTS_DIR / "sensibilite_budget.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    PARTIAL.unlink(missing_ok=True)
    print({k: {kk: vv for kk, vv in v.items() if kk != "details"} for k, v in out.items()})


if __name__ == "__main__":
    main()
