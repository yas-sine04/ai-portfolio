"""Choix des hyperparamètres sur valid, puis mesure finale sur test (modèles réappris sur train + valid).

Deux populations de cibles, pour les mêmes utilisateurs connus :
- « tous » : tous les jeux qu'ils ont achetés pendant la période, y compris les nouveautés ;
- « connus » : seulement les jeux déjà présents à l'apprentissage (le protocole habituel).
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import config, content, data, metrics, models


def candidates() -> dict[str, list]:
    return {
        "popularite": [models.Popularity(None)] + [models.Popularity(d) for d in config.RECENT_DAYS],
        "itemknn": [models.ItemKNN(k) for k in config.KNN_NEIGHBORS],
        "ease": [models.EASE(lam, config.EASE_MAX_ITEMS) for lam in config.EASE_LAMBDA],
        "contenu": [content.Content(h) for h in config.HALF_LIVES],
    }


def describe(m) -> str:
    if isinstance(m, models.Popularity):
        return f"popularité ({m.days} derniers jours)" if m.days else "popularité (toute la période)"
    if isinstance(m, models.ItemKNN):
        return f"ItemKNN (k = {m.k})"
    if isinstance(m, models.EASE):
        return f"EASE (λ = {m.lam:g})"
    if isinstance(m, content.Content):
        return f"contenu (demi-vie {m.half_life:g})"
    if isinstance(m, content.Hybrid):
        return f"hybride EASE + contenu (α = {m.alpha:g})"
    if isinstance(m, content.Trend):
        return f"hybride + popularité récente (β = {m.beta:g})"
    return type(m).__name__


def setup(stage: str):
    fit, target = data.stage(stage)
    inter = data.Interactions.build(fit, extra_items=data.new_items(stage))
    n_fit = fit["item_id"].nunique()
    tg_all = data.targets(inter, target)
    warm = [(u, t[t < n_fit]) for u, t in zip(tg_all.users, tg_all.items, strict=True)]
    warm = [(u, t) for u, t in warm if len(t)]
    tg_warm = data.Targets(np.array([u for u, _ in warm]), [t for _, t in warm], {})
    return inter, n_fit, tg_all, tg_warm


def evaluate(model, inter, n_fit: int, tg_all, tg_warm) -> dict:
    t = time.time()
    recs = metrics.top_k(model, inter, tg_all.users, config.K)
    pos = {u: n for n, u in enumerate(tg_all.users)}
    out = {"duree_s": round(time.time() - t, 1)}
    for name, tg in (("tous", tg_all), ("connus", tg_warm)):
        r = recs[[pos[u] for u in tg.users]]
        m = metrics.per_user(r, tg, config.K)
        out[name] = {k: float(v.mean()) for k, v in m.items()}
        out[name + "_par_utilisateur"] = m
    out["couverture"] = metrics.coverage(recs, len(inter.items))
    out["part_nouveautes_recommandees"] = float((recs >= n_fit).mean())
    return out


def _public(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.endswith("_par_utilisateur")}


def select(log=print) -> dict:
    """Grilles sur valid ; critère : NDCG@10 sur « tous »."""
    inter, n_fit, tg_all, tg_warm = setup("valid")
    E = content.embeddings(inter.items)
    log(json.dumps(tg_all.stats, ensure_ascii=False))
    results, best = {}, {}
    for family, grid in candidates().items():
        for m in grid:
            t = time.time()
            m.fit(inter, E=E) if family == "contenu" else m.fit(inter)
            r = evaluate(m, inter, n_fit, tg_all, tg_warm)
            r["apprentissage_s"] = round(time.time() - t - r["duree_s"], 1)
            results[describe(m)] = _public(r)
            log(f"{describe(m):40s} NDCG@10 tous {r['tous']['ndcg']:.4f}  connus {r['connus']['ndcg']:.4f}")
            if family not in best or r["tous"]["ndcg"] > best[family][1]:
                best[family] = (m, r["tous"]["ndcg"])
    def combine(family: str, m) -> None:
        r = evaluate(m, inter, n_fit, tg_all, tg_warm)
        results[describe(m)] = _public(r)
        log(f"{describe(m):40s} NDCG@10 tous {r['tous']['ndcg']:.4f}  connus {r['connus']['ndcg']:.4f}")
        if family not in best or r["tous"]["ndcg"] > best[family][1]:
            best[family] = (m, r["tous"]["ndcg"])

    for a in config.ALPHAS:
        combine("hybride", content.Hybrid(best["ease"][0], best["contenu"][0], a))
    for b in config.BETAS:
        combine("tendance", content.Trend(best["hybride"][0], best["popularite"][0], b))
    choice = {f: describe(m) for f, (m, _) in best.items()}
    out = {"cibles": tg_all.stats, "utilisateurs_connus_cibles_connues": len(tg_warm.users), "resultats": results,
           "choix": choice}
    (config.REPORTS / "validation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def _param(description: str, name: str) -> float:
    """« hybride EASE + contenu (α = 0.75) » → 0.75"""
    return float(description.split(f"{name} = ")[1].rstrip(")"))


def final(log=print) -> dict:
    """Configurations choisies sur valid, réapprises sur train + valid, mesurées une fois sur test."""
    choice = json.loads((config.REPORTS / "validation.json").read_text())["choix"]
    inter, n_fit, tg_all, tg_warm = setup("test")
    E = content.embeddings(inter.items)
    chosen = {}
    for family, grid in candidates().items():
        m = next(x for x in grid if describe(x) == choice[family])
        m.fit(inter, E=E) if family == "contenu" else m.fit(inter)
        chosen[family] = m
    chosen["hybride"] = content.Hybrid(chosen["ease"], chosen["contenu"], _param(choice["hybride"], "α"))
    chosen["tendance"] = content.Trend(chosen["hybride"], chosen["popularite"], _param(choice["tendance"], "β"))
    res = {f: evaluate(m, inter, n_fit, tg_all, tg_warm) for f, m in chosen.items()}
    out = {"cibles": tg_all.stats, "utilisateurs_connus_cibles_connues": len(tg_warm.users), "modeles": {}}
    for f, r in res.items():
        row = _public(r)
        for pop in ("tous", "connus"):
            for metric in ("ndcg", "recall"):
                x = r[pop + "_par_utilisateur"][metric]
                row[pop][metric + "_ic"] = metrics.bootstrap(x, config.N_BOOTSTRAP)
                if f != "popularite":
                    row[pop][metric + "_contre_popularite"] = metrics.paired(
                        x, res["popularite"][pop + "_par_utilisateur"][metric], config.N_BOOTSTRAP)
        row["configuration"] = describe(chosen[f])
        out["modeles"][f] = row
        log(f"{describe(chosen[f]):40s} NDCG@10 tous {r['tous']['ndcg']:.4f}  connus {r['connus']['ndcg']:.4f}")
    out["par_historique"] = by_history(inter, tg_all, res)
    (config.REPORTS / "test.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


HISTORY_BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, None)]


def by_history(inter, tg, res: dict) -> list[dict]:
    """NDCG@10 (population « tous ») selon le nombre d'achats du joueur à l'apprentissage."""
    hist = np.asarray(inter.X[tg.users].sum(axis=1)).ravel()
    rows = []
    for lo, hi in HISTORY_BUCKETS:
        mask = (hist >= lo) & (hist <= (hi or np.inf))
        row = {"achats_min": lo, "achats_max": hi, "utilisateurs": int(mask.sum()), "ndcg": {}, "ndcg_ic": {}}
        for f, r in res.items():
            x = r["tous_par_utilisateur"]["ndcg"][mask]
            row["ndcg"][f] = float(x.mean()) if len(x) else None
            row["ndcg_ic"][f] = metrics.bootstrap(x, config.N_BOOTSTRAP) if len(x) else None
        rows.append(row)
    return rows


def export(dest=None, log=print):
    """Artefacts du service : modèles choisis, réappris sur toutes les périodes (train + valid + test)."""
    import pandas as pd
    import scipy.sparse as sp
    dest = dest or config.WORK / "service"
    dest.mkdir(parents=True, exist_ok=True)
    choice = json.loads((config.REPORTS / "validation.json").read_text())["choix"]
    every = pd.concat([data.split(s) for s in ("train", "valid", "test")], ignore_index=True)
    inter = data.Interactions.build(every)
    grid = candidates()
    ease = next(x for x in grid["ease"] if describe(x) == choice["ease"]).fit(inter)
    E = content.embeddings(inter.items)
    cont = next(x for x in grid["contenu"] if describe(x) == choice["contenu"]).fit(inter, E=E)
    pop = next(x for x in grid["popularite"] if describe(x) == choice["popularite"]).fit(inter)
    titles = content.metadata(set(inter.items)).set_index("item_id")["titre"]
    pd.DataFrame({"item_id": inter.items, "titre": titles.reindex(inter.items).fillna("").to_numpy()}).to_parquet(
        dest / "articles.parquet")
    pd.DataFrame({"user_id": inter.users}).to_parquet(dest / "utilisateurs.parquet")
    sp.save_npz(dest / "historique.npz", inter.X)
    np.savez(dest / "modeles.npz", B=ease.B, cols=ease.cols, E=cont.E, P=cont.P, popularite=pop.scores)
    meta = {"alpha": _param(choice["hybride"], "α"), "beta": _param(choice["tendance"], "β"), "k": config.K,
            "ease": choice["ease"], "contenu": choice["contenu"], "popularite": choice["popularite"]}
    (dest / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    log(f"artefacts : {dest} ({len(inter.users)} joueurs, {len(inter.items)} jeux)")
    return dest
