"""API de prédiction servie dans l'image Docker. Autonome : ne dépend que de MLflow (skinny) et du modèle exporté.

    MODEL_DIR=/srv/model uvicorn serve:app
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/srv/model"))
app = FastAPI(title="Durée de course taxi", version="1.0")
_model = mlflow.pyfunc.load_model(str(MODEL_DIR))
_info = json.loads((MODEL_DIR / "version.json").read_text()) if (MODEL_DIR / "version.json").exists() else {}


class Course(BaseModel):
    pickup_datetime: datetime
    PULocationID: int = Field(ge=1, le=263)
    DOLocationID: int = Field(ge=1, le=263)
    passenger_count: float | None = None


class Requete(BaseModel):
    courses: list[Course] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"statut": "ok", **_info}


@app.post("/predict")
def predict(req: Requete) -> dict:
    t = time.perf_counter()
    df = pd.DataFrame([c.model_dump() for c in req.courses])
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"]).dt.tz_localize(None)
    df = df.astype({"PULocationID": "int64", "DOLocationID": "int64", "passenger_count": "float64"})
    try:
        minutes = _model.predict(df)["duree_min"].round(1).tolist()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency = round((time.perf_counter() - t) * 1000, 1)
    return {"duree_min": minutes, "modele": _info.get("version"), "latence_ms": latency}
