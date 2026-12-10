"""Analyse descriptive des runs déjà faits (aucun appel au LLM, rien n'est re-choisi).

Pour chaque split et chaque système : coût (tokens, latence) et forme des réponses fausses, en
ré-exécutant la requête prédite et la requête de référence :
- « colonnes en trop » : en ne gardant que certaines colonnes du résultat prédit, on retrouve exactement
  le résultat attendu (le modèle a répondu juste, mais avec des colonnes non demandées) ;
- « nb de colonnes différent » (autre cas) ;
- mêmes colonnes : « écart d'arrondi seulement » (égal une fois les nombres arrondis à 2 décimales ; compté
  faux, comme dans la métrique officielle), sinon « nb de lignes différent » ou « même nb de lignes,
  autres valeurs ».

PYTHONPATH=src python scripts/analyse_erreurs.py        →  reports/analyse_erreurs.json
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from itertools import permutations

from analyst import db
from analyst.config import REPORTS_DIR
from analyst.evaluate import EVAL_TIMEOUT_S, db_path, gold_rows, load_runs, questions, same_result

SYSTEMS = {"dev": ["officiel", "agent"], "test_eval": ["officiel", "agent"]}
MAX_PROJ_COLS = 6


def projection_matches(pred: list, gold: list) -> bool:
    """Une sélection ordonnée de colonnes du résultat prédit redonne-t-elle le résultat attendu ?"""
    if not pred or not gold:
        return False
    w_pred, w_gold = len(pred[0]), len(gold[0])
    if w_gold >= w_pred or w_pred > MAX_PROJ_COLS:
        return False
    target = set(map(tuple, gold))
    return any({tuple(r[i] for i in cols) for r in pred} == target for cols in permutations(range(w_pred), w_gold))


def rounded(rows: list) -> set:
    return {tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows}


def main() -> None:
    qs = questions()
    cons: dict[str, object] = {}
    out = {}
    for split, systems in SYSTEMS.items():
        out[split] = {}
        for system in systems:
            runs = load_runs(split, system)
            shapes = Counter()
            for qid, r in runs.items():
                if r["correct"] or r["error"] or not r["n_rows"]:
                    continue                                    # juste, erreur/refus, ou résultat vide
                q = qs[qid]
                con = cons.setdefault(q["db_id"], db.connect(db_path(q["db_id"])))
                gold = gold_rows(q, con)
                pred = db.execute(con, r["sql"], timeout_s=EVAL_TIMEOUT_S, max_rows=10**6).rows
                assert not same_result(pred, gold), qid
                if projection_matches(pred, gold):
                    shapes["colonnes en trop"] += 1
                elif gold and len(pred[0]) != len(gold[0]):
                    shapes["nb de colonnes différent"] += 1
                elif rounded(pred) == rounded(gold):
                    shapes["écart d'arrondi seulement"] += 1
                elif len(set(map(tuple, pred))) != len(set(map(tuple, gold))):
                    shapes["nb de lignes différent"] += 1
                else:
                    shapes["même nb de lignes, autres valeurs"] += 1
            lat = [r["latency_s"] for r in runs.values()]
            out[split][system] = {
                "n": len(runs),
                "faux_par_forme": dict(shapes),
                "tokens_generes_moyen": round(statistics.mean(r["completion_tokens"] for r in runs.values())),
                "tokens_prompt_moyen": round(statistics.mean(r["prompt_tokens"] for r in runs.values())),
                "latence_mediane_s": round(statistics.median(lat), 1),
                "latence_moyenne_s": round(statistics.mean(lat), 1),
                "latence_totale_h": round(sum(lat) / 3600, 2),
            }
            print(split, system, out[split][system], flush=True)
    path = REPORTS_DIR / "analyse_erreurs.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("→", path)


if __name__ == "__main__":
    main()
