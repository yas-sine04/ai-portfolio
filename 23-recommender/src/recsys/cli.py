"""python -m recsys <commande>"""
from __future__ import annotations

import argparse
import json

from . import config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="recsys")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validation", help="grilles des modèles sur la période valid")
    sub.add_parser("test", help="configurations choisies, réapprises sur train + valid, mesurées sur test")
    sub.add_parser("export", help="artefacts du service (modèles choisis, appris sur toutes les périodes)")
    sub.add_parser("figures")
    a = p.parse_args(argv)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    config.WORK.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    if a.cmd == "validation":
        from . import experiment
        print(json.dumps(experiment.select(log)["choix"], ensure_ascii=False, indent=1))
    elif a.cmd == "test":
        from . import experiment
        experiment.final(log)
    elif a.cmd == "export":
        from . import experiment
        experiment.export(log=log)
    elif a.cmd == "figures":
        from . import figures
        figures.main()


if __name__ == "__main__":
    main()
