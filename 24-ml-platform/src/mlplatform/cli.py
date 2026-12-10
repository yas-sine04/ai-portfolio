"""python -m mlplatform <commande>"""
from __future__ import annotations

import argparse
import json
import os


def main(argv: list[str] | None = None) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    p = argparse.ArgumentParser(prog="mlplatform")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-stockage", help="buckets et clés de service dans Garage (idempotent)")
    s = sub.add_parser("ingerer", help="contrat de données puis dépôt des mois dans le lac")
    s.add_argument("mois", nargs="+")
    s = sub.add_parser("liberer", help="sort un mois de quarantaine (décision d'opérateur, motif obligatoire)")
    s.add_argument("mois", nargs="+")
    s.add_argument("--motif", required=True)
    sub.add_parser("initialiser", help="premier champion (janvier-février 2024) s'il n'y en a pas")
    sub.add_parser("pipeline", help="réentraînement manuel sur les retours de production")
    sub.add_parser("retour-arriere", help="remet la version « precedent » en service")
    sub.add_parser("statut", help="versions du registre et alias")
    s = sub.add_parser("charge", help="rejoue une semaine de courses contre le service")
    s.add_argument("--url", default="http://127.0.0.1:8000")
    s.add_argument("--semaine", required=True)
    s.add_argument("--minutes", type=float, default=5)
    s.add_argument("--debit", type=float, default=40.0, help="courses par seconde")
    s = sub.add_parser("chronologie", help="relevé de la démonstration (Prometheus, contrôleur, registre)")
    s.add_argument("--debut", required=True, help="horodatage UTC ISO du début de la démonstration")
    s.add_argument("--fin", required=True)
    s.add_argument("--phase", action="append", default=[], help="« libellé=horodatage » (repère sur la figure)")
    sub.add_parser("figures")
    a = p.parse_args(argv)
    log = lambda s: print(s, flush=True)  # noqa: E731

    if a.cmd == "init-stockage":
        from . import garage
        out = garage.setup(os.environ["GARAGE_ADMIN_URL"], os.environ["GARAGE_ADMIN_TOKEN"], garage.keys_from_env(),
                           log=log)
        log(json.dumps(out["cles"]))
    elif a.cmd == "ingerer":
        from . import ingest, storage
        ingest.run(a.mois, storage.lake(), log=log)
    elif a.cmd == "liberer":
        from . import ingest, storage
        for m in a.mois:
            ingest.release(m, a.motif, storage.lake(), log=log)
    elif a.cmd == "initialiser":
        from . import pipeline, storage
        log(pipeline.summary_json(pipeline.bootstrap(storage.lake(), log=log)))
    elif a.cmd == "pipeline":
        from . import pipeline, storage
        log(pipeline.summary_json(pipeline.run(storage.lake(), storage.events(), trigger="manuel", log=log)))
    elif a.cmd == "retour-arriere":
        from . import pipeline
        log(json.dumps(pipeline.rollback()))
    elif a.cmd == "statut":
        from . import registry
        c = registry.client()
        aliases: dict[str, list[str]] = {}      # la recherche ne renvoie pas les alias
        for alias, version in c.get_registered_model(registry.config.MODEL_NAME).aliases.items():
            aliases.setdefault(str(version), []).append(alias)     # version : int ou str selon le store
        for v in sorted(c.search_model_versions(f"name='{registry.config.MODEL_NAME}'"), key=lambda v: int(v.version)):
            names = ",".join(sorted(aliases.get(str(v.version), []))) or "-"
            log(f"v{v.version} {names:22s} {v.tags.get('fenetre', '')} {v.tags.get('declencheur', '')} "
                f"porte={v.tags.get('porte', '-')}")
    elif a.cmd == "charge":
        from . import loadgen
        log(json.dumps(loadgen.run(a.url, a.semaine, a.minutes, a.debit, log=log)))
    elif a.cmd == "chronologie":
        from . import timeline
        phases = [tuple(x.split("=", 1)) for x in a.phase]
        out = timeline.collect(a.debut, a.fin, phases)
        log(json.dumps({k: v for k, v in out.items() if k not in ("executions", "journal_alertes")},
                       ensure_ascii=False, indent=1))
        for run in out["executions"]:
            log(json.dumps(run, ensure_ascii=False, default=str))
    elif a.cmd == "figures":
        from . import figures
        figures.main()


if __name__ == "__main__":
    main()
