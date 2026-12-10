"""Prédiction avec le modèle du registre MLflow (alias « champion » par défaut).

    python -m taxi_eta.predict --depart 132 --arrivee 161 --heure "2024-03-12 17:30"
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd

from . import config


def zone_names() -> dict[int, str]:
    path = config.RAW / "taxi_zone_lookup.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {int(r.LocationID): f"{r.Zone} ({r.Borough})" for r in df.itertuples()}


def predict(requests: pd.DataFrame, alias: str = "champion") -> pd.DataFrame:
    mlflow.set_tracking_uri(config.TRACKING_URI)
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{alias}")
    return model.predict(requests)


def main() -> None:
    ap = argparse.ArgumentParser(description="Durée estimée d'une course de taxi à New York")
    ap.add_argument("--depart", type=int, required=True, help="identifiant de zone TLC (1 à 263)")
    ap.add_argument("--arrivee", type=int, required=True)
    ap.add_argument("--heure", required=True, help="date et heure de prise en charge, ex. 2024-03-12 17:30")
    ap.add_argument("--passagers", type=float, default=None)
    ap.add_argument("--alias", default="champion")
    args = ap.parse_args()
    req = pd.DataFrame({"pickup_datetime": [pd.Timestamp(args.heure)], "PULocationID": [args.depart],
                        "DOLocationID": [args.arrivee], "passenger_count": [args.passagers]})
    minutes = float(predict(req, args.alias)["duree_min"].iloc[0])
    names = zone_names()
    print(f"{names.get(args.depart, args.depart)} → {names.get(args.arrivee, args.arrivee)}, "
          f"{args.heure} : environ {minutes:.0f} min (modèle {config.MODEL_NAME}@{args.alias})")


if __name__ == "__main__":
    main()
