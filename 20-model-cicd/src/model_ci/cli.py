"""Les étapes du pipeline, une sous-commande chacune. La CI (GitHub Actions) les enchaîne ; `make ci` aussi.

Code de sortie 1 si l'étape échoue : le job s'arrête et les étapes suivantes ne tournent pas.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from taxi_eta import config as tconfig  # noqa: E402

from . import config, datacheck, report, training  # noqa: E402


def cmd_validate(a) -> int:
    path = Path(a.fichier) if a.fichier else tconfig.RAW / f"yellow_tripdata_{a.mois}.parquet"
    ref = tconfig.RAW / f"yellow_tripdata_{a.reference}.parquet"
    r = datacheck.validate(path, a.mois, ref, a.reference)
    md = f"### Contrat de données {a.mois} : {'✅ conforme' if r['ok'] else '❌ non conforme'}\n\n" + \
        report.table(r["controles"])
    report.write(f"donnees-{a.mois}", r, md)
    return 0 if r["ok"] else 1


def cmd_train(a) -> int:
    r = training.train(a.mois.split(","), a.alias, seed=a.graine, fault=a.faute, sample=a.echantillon)
    report.write(f"entrainement-{a.alias}", r, f"### Entraînement : version {r['version']} sous l'alias "
                 f"« {r['alias']} » ({r['lignes']:,} courses de {', '.join(r['mois'])}, "
                 f"{r['duree_s']} s, faute : {r['faute']})".replace(",", " ", 1))
    return 0


def cmd_bootstrap(a) -> int:
    if training.alias_version("champion") is not None:
        print("un champion existe déjà : rien à faire")
        return 0
    a.mois, a.alias = ",".join(config.BOOTSTRAP_MONTHS), "champion"
    return cmd_train(a)


def cmd_gate(a) -> int:
    from . import gate
    r = gate.run(a.mois)
    report.write("porte", r, report.gate_markdown(r))
    return 0 if r["ok"] else 1


def cmd_promote(a) -> int:
    from mlflow.tracking import MlflowClient
    r = json.loads((config.OUT / "porte.json").read_text())
    if not r["ok"]:
        print("porte refusée : pas de promotion")
        return 1
    if training.alias_version("candidat") != r["candidat"]:
        print("le candidat a changé depuis la porte : promotion annulée")
        return 1
    client = MlflowClient()
    old = r["champion"]
    client.set_registered_model_alias(config.MODEL_NAME, "champion", r["candidat"])
    if old:
        client.set_registered_model_alias(config.MODEL_NAME, "ancien-champion", old)
    client.set_model_version_tag(config.MODEL_NAME, str(r["candidat"]), "promu_le", time.strftime("%Y-%m-%d %H:%M"))
    report.write("promotion", {"champion": r["candidat"], "ancien_champion": old},
                 f"### Promotion : la version {r['candidat']} devient « champion »"
                 + (f" (la version {old} passe « ancien-champion », pour revenir en arrière)" if old else ""))
    return 0


def cmd_alias(a) -> int:
    """Pose un alias sur une version : retour arrière manuel (champion → version précédente) ou rejeu d'une porte."""
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(config.TRACKING_URI)
    MlflowClient().set_registered_model_alias(config.MODEL_NAME, a.nom, a.version)
    print(f"alias « {a.nom} » → version {a.version}")
    return 0


def cmd_export(a) -> int:
    import mlflow
    mlflow.set_tracking_uri(config.TRACKING_URI)
    dest = Path(a.dest)
    shutil.rmtree(dest, ignore_errors=True)
    version = training.alias_version(a.alias)
    mlflow.artifacts.download_artifacts(f"models:/{config.MODEL_NAME}@{a.alias}", dst_path=str(dest))
    (dest / "version.json").write_text(json.dumps({"modele": config.MODEL_NAME, "version": version,
                                                   "alias": a.alias}))
    print(f"modèle v{version} exporté dans {dest}")
    return 0


def cmd_smoke(a) -> int:
    """Teste l'API déployée comme le ferait un client : santé, prédictions plausibles, erreur propre, latence."""
    def call(path, payload=None):
        req = urllib.request.Request(a.url + path, data=json.dumps(payload).encode() if payload else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    checks = []
    status, health = call("/health")
    checks.append({"controle": "GET /health", "valeur": status, "condition": "= 200", "ok": status == 200})
    rush = {"courses": [{"pickup_datetime": "2024-04-16T17:30:00", "PULocationID": a.depart, "DOLocationID": a.arrivee,
                         "passenger_count": 1}, {"pickup_datetime": "2024-04-16T04:00:00", "PULocationID": a.depart,
                                                 "DOLocationID": a.arrivee}]}
    status, body = call("/predict", rush)
    vals = body.get("duree_min", [0, 0]) if status == 200 else [0, 0]
    checks.append({"controle": f"POST /predict zone {a.depart} → {a.arrivee}, 17 h 30 puis 4 h (min)", "valeur": vals,
                   "condition": "200, entre 1 et 120 min, pointe > nuit",
                   "ok": status == 200 and all(1 <= v <= 120 for v in vals) and vals[0] > vals[1]})
    status, _ = call("/predict", {"courses": [{"pickup_datetime": "2024-04-16T17:30:00", "PULocationID": 999,
                                               "DOLocationID": 161}]})
    checks.append({"controle": "zone 999 refusée proprement", "valeur": status, "condition": "= 422",
                   "ok": status == 422})
    times = []
    one = {"courses": rush["courses"][:1]}
    for _ in range(50):
        t = time.perf_counter()
        call("/predict", one)
        times.append((time.perf_counter() - t) * 1000)
    p95 = statistics.quantiles(times, n=20)[-1]
    checks.append({"controle": "latence HTTP p95 (ms, 50 requêtes)", "valeur": round(p95, 1), "condition": "<= 200",
                   "ok": p95 <= 200})
    ok = all(c["ok"] for c in checks)
    report.write("smoke", {"ok": ok, "sante": health, "controles": checks},
                 f"### Test de fumée de l'image : {'✅' if ok else '❌'} (modèle v{health.get('version')})\n\n"
                 + report.table(checks))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="model-ci", description=__doc__)
    sub = ap.add_subparsers(dest="etape", required=True)
    p = sub.add_parser("validate-data", help="contrat de données d'un mois brut")
    p.add_argument("--mois", required=True)
    p.add_argument("--fichier")
    p.add_argument("--reference", default=config.REFERENCE_MONTH)
    p.set_defaults(func=cmd_validate)
    for name, func in [("train", cmd_train), ("bootstrap", cmd_bootstrap)]:
        p = sub.add_parser(name)
        p.add_argument("--mois", default=",".join(config.CANDIDATE_MONTHS))
        p.add_argument("--alias", default="candidat")
        p.add_argument("--graine", type=int, default=0)
        p.add_argument("--faute", default="aucune", choices=list(training.FAULTS))
        p.add_argument("--echantillon", type=int, default=None)
        p.set_defaults(func=func)
    p = sub.add_parser("gate", help="porte de promotion")
    p.add_argument("--mois", default=config.GATE_MONTH)
    p.set_defaults(func=cmd_gate)
    sub.add_parser("promote").set_defaults(func=cmd_promote)
    p = sub.add_parser("alias", help="pose un alias sur une version (retour arrière : --nom champion)")
    p.add_argument("--nom", required=True)
    p.add_argument("--version", type=int, required=True)
    p.set_defaults(func=cmd_alias)
    p = sub.add_parser("export", help="télécharge un modèle du registre pour l'image Docker")
    p.add_argument("--alias", default="candidat")
    p.add_argument("--dest", default=str(config.PROJECT / "serving" / "model"))
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("smoke", help="test de fumée de l'API déployée")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--depart", type=int, default=132, help="zone de départ du trajet témoin (132 : JFK)")
    p.add_argument("--arrivee", type=int, default=161, help="zone d'arrivée (161 : Midtown Center)")
    p.set_defaults(func=cmd_smoke)
    a = ap.parse_args(argv)
    sys.exit(a.func(a))


if __name__ == "__main__":
    main()
