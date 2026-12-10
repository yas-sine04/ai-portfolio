"""Évalue le pipeline lui-même : arrête-t-il ce qu'il doit arrêter, et laisse-t-il passer ce qui est sain ?

Scénarios fixés avant toute exécution, avec le verdict attendu :
- contrat de données sur les 4 vrais mois, puis sur 4 mois corrompus de façons réalistes ;
- candidats sains : réentraînement mensuel, puis 5 graines différentes sur la fenêtre du champion ;
- candidats fautifs : 4 fautes injectées à l'entraînement.
Tous les candidats sont jugés contre le même champion (janvier-février, graine 0), sur avril.

    python scripts/scenarios.py              # porte v1 : environ 1 h 30 sur 4 cœurs CPU
    python scripts/scenarios.py --porte-v2   # porte v2 : rejuge les candidats, puis 5 nouvelles graines (≈ 50 min)
    python scripts/scenarios.py --contrat-v2 # contrat v2 : mois corrompus et 11 vrais mois (≈ 3 min)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT / "reports" / "scenarios"
RAW = Path(os.environ.get("TAXI_RAW", PROJECT.parent / "data" / "raw" / "nyc_taxi"))
CORRUPT = WORK / "donnees_corrompues"
ENV = {**os.environ, "MODEL_CI_OUT": str(WORK / "out"), "MLFLOW_TRACKING_URI": f"sqlite:///{WORK / 'mlflow.db'}",
       "MODEL_CI_ARTIFACTS": str(WORK / "mlartifacts"), "MLFLOW_DISABLE_AGENT_HINT": "1"}
RESULTS = PROJECT / "reports" / "scenarios.json"
RESULTS_V1 = PROJECT / "reports" / "scenarios_porte_v1.json"
RESULTS_CONTRACT = PROJECT / "reports" / "contrat_donnees_v2.json"


def step(*args: str) -> tuple[int, float]:
    t = time.time()
    code = subprocess.run([sys.executable, "-W", "ignore", "-m", "model_ci", *args], env=ENV, cwd=PROJECT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    return code, round(time.time() - t, 1)


def out(name: str) -> dict:
    return json.loads((WORK / "out" / f"{name}.json").read_text())


def corrupt_months() -> dict[str, tuple[Path, str]]:
    """Quatre défauts réels de livraison de données, fabriqués à partir d'avril 2024."""
    CORRUPT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(RAW / "yellow_tripdata_2024-04.parquet")
    cases = {}
    bad = df.copy()
    idx = bad.sample(frac=0.3, random_state=0).index
    bad.loc[idx, "tpep_dropoff_datetime"] = bad.loc[idx, "tpep_pickup_datetime"]
    cases["heures-arrivee-ecrasees"] = (bad, "30 % des heures d'arrivée égales à l'heure de départ (bug d'un éditeur)")
    cases["colonne-renommee"] = (df.rename(columns={"PULocationID": "pulocationid"}),
                                 "colonne renommée en minuscules par le fournisseur")
    cases["mois-tronque"] = (df[df["tpep_pickup_datetime"] < "2024-04-11"],
                             "livraison partielle : seulement les 10 premiers jours")
    cases["zones-decalees"] = (df.assign(PULocationID=df["PULocationID"] % 263 + 1,
                                         DOLocationID=df["DOLocationID"] % 263 + 1),
                               "identifiants de zones décalés d'un cran (tous restent valides)")
    paths = {}
    for name, (frame, why) in cases.items():
        path = CORRUPT / f"{name}.parquet"
        frame.to_parquet(path)
        paths[name] = (path, why)
    return paths


def gate_record(name: str, months: str, seed: int, fault: str, expected: str, t_train: float | None,
                echantillon: str) -> dict:
    code_g, t_gate = step("gate")
    g = out("porte")
    return {"cas": name, "mois": months, "graine": seed, "faute": fault, "attendu": expected,
            "obtenu": "accepté" if code_g == 0 else "refusé", "version": g["candidat"], "porte": g["porte"],
            "echantillon": echantillon, "mae_candidat": g["mae_candidat"], "mae_champion": g.get("mae_champion"),
            "mae_reference": g["mae_reference"], "comparaison_champion": g["comparaison_champion"],
            "comportement": g.get("comportement"), "echecs": [c["controle"] for c in g["controles"] if not c["ok"]],
            "controles": g["controles"], "duree_entrainement_s": t_train, "duree_porte_s": t_gate}


def main_v1() -> None:
    """Première évaluation, avec la porte v1 (seuils absolus pour tous les tests comportementaux)."""
    WORK.mkdir(parents=True, exist_ok=True)
    results = {"donnees": [], "candidats": []}

    # 1. Contrat de données
    for m in ["2024-01", "2024-02", "2024-03", "2024-04"]:
        code, _ = step("validate-data", "--mois", m)
        results["donnees"].append({"cas": f"vrai mois {m}", "attendu": "conforme", "obtenu":
                                   "conforme" if code == 0 else "bloqué",
                                   "echecs": [c["controle"] for c in out(f"donnees-{m}")["controles"] if not c["ok"]]})
    for name, (path, why) in corrupt_months().items():
        code, _ = step("validate-data", "--mois", "2024-04", "--fichier", str(path))
        failed = [c["controle"] for c in out("donnees-2024-04")["controles"] if not c["ok"]]
        results["donnees"].append({"cas": name, "description": why, "attendu": "bloqué",
                                   "obtenu": "conforme" if code == 0 else "bloqué", "echecs": failed})

    # 2. Champion de départ, puis chaque candidat jugé contre lui
    code, t_boot = step("bootstrap")
    assert code == 0, "bootstrap en échec"
    results["champion"] = {**out("entrainement-champion"), "duree_s": t_boot}
    for name, months, seed, fault, expected in CANDIDATES:
        code_t, t_train = step("train", "--mois", months, "--graine", str(seed), "--faute", fault)
        assert code_t == 0, f"entraînement {name} en échec"
        results["candidats"].append(gate_record(name, months, seed, fault, expected, t_train, "évaluation initiale"))
        RESULTS_V1.write_text(json.dumps(results, indent=2, ensure_ascii=False))


def main_v2() -> None:
    """Porte v2 : on rejuge les mêmes candidats (dans l'échantillon qui a motivé la correction), puis on vérifie
    la correction sur 5 graines jamais vues (hors échantillon)."""
    v1 = json.loads(RESULTS_V1.read_text())
    results = {"donnees": v1["donnees"], "champion": v1["champion"], "candidats": []}
    for c in v1["candidats"]:
        step("alias", "--nom", "candidat", "--version", str(c["version"]))
        results["candidats"].append(gate_record(c["cas"], c["mois"], c["graine"], c["faute"], c["attendu"],
                                                c["duree_entrainement_s"], "rejugé (a motivé la correction)"))
        RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for seed in range(6, 11):
        code_t, t_train = step("train", "--mois", "2024-01,2024-02", "--graine", str(seed))
        assert code_t == 0
        results["candidats"].append(gate_record(f"graine-{seed}", "2024-01,2024-02", seed, "aucune", "accepté",
                                                t_train, "nouveau (hors échantillon)"))
        RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False))


def main_contract_v2() -> None:
    """Contrat v2 (PSI des zones ajouté) : les mêmes 4 mois corrompus, puis 11 vrais mois dont 8 jamais vus
    (mai à décembre 2024), pour mesurer les fausses alertes hors échantillon."""
    results = []
    for name, (path, why) in corrupt_months().items():
        code, _ = step("validate-data", "--mois", "2024-04", "--fichier", str(path))
        failed = [c["controle"] for c in out("donnees-2024-04")["controles"] if not c["ok"]]
        results.append({"cas": name, "description": why, "attendu": "bloqué",
                        "obtenu": "conforme" if code == 0 else "bloqué", "echecs": failed})
    for month in [f"2024-{m:02d}" for m in range(2, 13)]:
        code, _ = step("validate-data", "--mois", month)
        r = out(f"donnees-{month}")
        results.append({"cas": f"vrai mois {month}", "echantillon": "hors échantillon" if month >= "2024-05" else
                        "mois du projet", "attendu": "conforme", "obtenu": "conforme" if code == 0 else "bloqué",
                        "echecs": [c["controle"] for c in r["controles"] if not c["ok"]],
                        "mesures": {c["controle"]: c["valeur"] for c in r["controles"]}})
    RESULTS_CONTRACT.write_text(json.dumps(results, indent=2, ensure_ascii=False))


CANDIDATES = [("reentrainement-mensuel", "2024-02,2024-03", 0, "aucune", "accepté")]
CANDIDATES += [(f"graine-{s}", "2024-01,2024-02", s, "aucune", "accepté") for s in range(1, 6)]
CANDIDATES += [(f"faute-{f}", "2024-02,2024-03", 0, f, "refusé")
               for f in ["fuseau-horaire", "sans-geometrie", "peu-arbres", "zones-decalees"]]


if __name__ == "__main__":
    if "--contrat-v2" in sys.argv:
        main_contract_v2()
    elif "--porte-v2" in sys.argv:
        main_v2()
    else:
        main_v1()
