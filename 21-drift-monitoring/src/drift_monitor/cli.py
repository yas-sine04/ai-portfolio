"""python -m drift_monitor <commande>"""
from __future__ import annotations

import argparse
import json
import os
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

from . import config  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="drift_monitor")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap", help="entraîne et enregistre le champion surveillé")
    sub.add_parser("replay", help="rejeu hebdomadaire : performance et dérive du champion")
    h = sub.add_parser("evidently", help="rapport Evidently HTML d'une semaine")
    h.add_argument("--semaine", required=True)
    sub.add_parser("analyse", help="les alertes de dérive annoncent-elles les baisses de performance ?")
    sub.add_parser("policies", help="politiques de réentraînement simulées sur le rejeu")
    sub.add_parser("figures")
    g = sub.add_parser("loadgen", help="rejoue des courses réelles contre le service (prédictions puis retours)")
    g.add_argument("--url", default="http://127.0.0.1:8000")
    g.add_argument("--semaine", required=True)
    g.add_argument("--minutes", type=float, default=5)
    g.add_argument("--debit", type=float, default=40.0)
    b = sub.add_parser("backfill", help="historique hebdomadaire au format OpenMetrics pour Prometheus")
    b.add_argument("--dest", default=str(config.WORK / "historique.om"))
    e = sub.add_parser("export", help="contexte de l'image du service (modèle, référence, code)")
    e.add_argument("--dest", default=str(config.PROJECT / "monitoring" / "service" / "build"))
    a = p.parse_args(argv)
    config.REPORTS.mkdir(parents=True, exist_ok=True)

    if a.cmd == "bootstrap":
        from . import model
        print(json.dumps(model.bootstrap(), ensure_ascii=False, default=str))
    elif a.cmd == "replay":
        from . import replay
        print(json.dumps(replay.run(lambda s: print(s, flush=True)), ensure_ascii=False, default=str)[:400])
    elif a.cmd == "evidently":
        from . import replay
        print(replay.evidently_html(a.semaine))
    elif a.cmd == "analyse":
        from . import analysis
        print(json.dumps(analysis.run(), ensure_ascii=False, indent=1, default=str))
    elif a.cmd == "policies":
        from . import policies
        print(json.dumps(policies.run(lambda s: print(s, flush=True)), ensure_ascii=False, indent=1, default=str))
    elif a.cmd == "export":
        from pathlib import Path

        from . import export
        print(json.dumps(export.run(Path(a.dest)), ensure_ascii=False))
    elif a.cmd == "backfill":
        from pathlib import Path

        from . import backfill
        print(json.dumps(backfill.write(Path(a.dest)), ensure_ascii=False))
    elif a.cmd == "loadgen":
        from . import loadgen
        print(json.dumps(loadgen.run(a.url, a.semaine, a.minutes, a.debit, log=lambda s: print(s, flush=True)),
                         ensure_ascii=False))
    elif a.cmd == "figures":
        from . import figures
        figures.main()
