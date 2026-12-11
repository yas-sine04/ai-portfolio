"""python -m infer_opt <commande>"""
from __future__ import annotations

import argparse
import json

from . import config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="infer_opt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baseline", help="TF-IDF + régression logistique (C choisi sur la validation)")
    t = sub.add_parser("train", help="affinage de DistilCamemBERT")
    t.add_argument("--pas-max", type=int, default=None, help="sonde de durée : s'arrête après N pas, n'enregistre rien")
    sub.add_parser("export", help="ONNX, graphe optimisé, INT8 dynamique et statique")
    sub.add_parser("validation", help="exactitude des variantes et des troncatures sur la validation")
    sub.add_parser("choisir", help="configuration servie, selon le critère fixé d'avance (validation + latence)")
    sub.add_parser("test", help="exactitude finale sur les 20 000 critiques de test (après `choisir`)")
    sub.add_parser("test-service", help="la configuration retenue sur le test, une critique par appel (après `test`)")
    b = sub.add_parser("bench", help="latence de chaque variante (un processus par mesure)")
    b.add_argument("--variantes", nargs="+", default=["tfidf", *config.VARIANTS])
    b.add_argument("--reprendre", action="store_true", help="garde les mesures de latence.json, fait les autres")
    one = sub.add_parser("bench-un", help="(interne) une mesure de latence, résultat JSON")
    one.add_argument("--variante", required=True)
    one.add_argument("--fils", type=int, default=4)
    one.add_argument("--lot", type=int, default=1)
    one.add_argument("--max-len", type=int, default=config.MAX_LEN)
    one.add_argument("--appels", type=int, default=config.LATENCY_CALLS)
    k = sub.add_parser("package", help="contexte de l'image du service (variante et troncature choisies)")
    k.add_argument("--variante", default=None, help="par défaut : celle de reports/choix.json")
    k.add_argument("--max-len", type=int, default=None, help="par défaut : celle de reports/choix.json")
    sv = sub.add_parser("controle-service", help="service lancé : réponses contre le calcul hors ligne, latence HTTP")
    sv.add_argument("--url", default="http://127.0.0.1:8000")
    sub.add_parser("figures")
    a = p.parse_args(argv)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    config.WORK.mkdir(parents=True, exist_ok=True)
    if a.cmd == "baseline":
        from . import baseline
        print(json.dumps(baseline.fit(), indent=1))
    elif a.cmd == "train":
        from . import train
        train.run(max_steps=a.pas_max, log=lambda s: print(s, flush=True))
    elif a.cmd == "export":
        from . import export
        export.run()
    elif a.cmd == "validation":
        from . import evaluate
        evaluate.dev()
    elif a.cmd == "choisir":
        from . import choice
        choice.run()
    elif a.cmd == "test":
        from . import evaluate
        evaluate.test()
    elif a.cmd == "test-service":
        from . import evaluate
        evaluate.served()
    elif a.cmd == "bench":
        from . import bench
        bench.run(a.variantes, resume=a.reprendre, log=lambda s: print(s, flush=True))
    elif a.cmd == "bench-un":
        from . import bench
        print(json.dumps(bench.measure(a.variante, a.fils, a.lot, a.max_len, a.appels)))
    elif a.cmd == "package":
        from . import export
        chosen = json.loads((config.REPORTS / "choix.json").read_text())["choix"] if (
            a.variante is None or a.max_len is None) else {}
        print(export.package(a.variante or chosen["variante"], a.max_len or chosen["max_len"]))
    elif a.cmd == "controle-service":
        from . import servicecheck
        servicecheck.run(a.url)
    elif a.cmd == "figures":
        from . import figures
        figures.main()


if __name__ == "__main__":
    main()
