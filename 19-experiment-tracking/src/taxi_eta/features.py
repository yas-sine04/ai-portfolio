"""Variables connues au moment de la commande : zones, date et heure, géométrie des zones.

La distance réellement parcourue (`trip_distance`) n'est connue qu'à l'arrivée : elle n'entre jamais dans
le modèle (sauf dans une expérience de référence explicitement marquée comme fuite).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island"]
REQUEST_COLUMNS = ["pickup_datetime", "PULocationID", "DOLocationID", "passenger_count"]

GROUPS = {
    "zones": ["PULocationID", "DOLocationID", "pu_borough", "do_borough"],
    "temps": ["hour", "minute_of_day", "dow", "weekend", "holiday", "day_of_year"],
    "geometrie": ["pu_x", "pu_y", "do_x", "do_y", "dist_km", "dx_km", "dy_km", "same_zone",
                  "pu_size_km", "do_size_km", "pu_airport", "do_airport"],
    "passagers": ["passenger_count"],
}
ALL_FEATURES = [c for g in GROUPS.values() for c in g]
CATEGORICAL = ["PULocationID", "DOLocationID", "pu_borough", "do_borough"]
LEAKY = "trip_distance"


def build(df: pd.DataFrame, zones: pd.DataFrame, leaky: bool = False) -> pd.DataFrame:
    """Transforme des courses (ou des requêtes) brutes en matrice de variables."""
    ts = pd.to_datetime(df["pickup_datetime"])
    pu = zones.reindex(df["PULocationID"].to_numpy())
    do = zones.reindex(df["DOLocationID"].to_numpy())
    if pu["x_km"].isna().any() or do["x_km"].isna().any():
        raise ValueError("zone inconnue : identifiants attendus entre 1 et 263")
    out = pd.DataFrame(index=df.index)
    out["PULocationID"] = df["PULocationID"].astype("int32").to_numpy()
    out["DOLocationID"] = df["DOLocationID"].astype("int32").to_numpy()
    out["pu_borough"] = pd.Categorical(pu["borough"].to_numpy(), categories=BOROUGHS).codes.astype("int8")
    out["do_borough"] = pd.Categorical(do["borough"].to_numpy(), categories=BOROUGHS).codes.astype("int8")
    out["hour"] = ts.dt.hour.to_numpy().astype("int8")
    out["minute_of_day"] = (ts.dt.hour * 60 + ts.dt.minute).to_numpy().astype("int16")
    out["dow"] = ts.dt.day_of_week.to_numpy().astype("int8")
    out["weekend"] = (out["dow"] >= 5).astype("int8")
    out["holiday"] = ts.dt.strftime("%Y-%m-%d").isin(config.HOLIDAYS).to_numpy().astype("int8")
    out["day_of_year"] = ts.dt.day_of_year.to_numpy().astype("int16")
    out["pu_x"], out["pu_y"] = pu["x_km"].to_numpy(), pu["y_km"].to_numpy()
    out["do_x"], out["do_y"] = do["x_km"].to_numpy(), do["y_km"].to_numpy()
    out["dx_km"] = out["do_x"] - out["pu_x"]
    out["dy_km"] = out["do_y"] - out["pu_y"]
    out["dist_km"] = np.hypot(out["dx_km"], out["dy_km"])
    out["same_zone"] = (out["PULocationID"] == out["DOLocationID"]).astype("int8")
    out["pu_size_km"], out["do_size_km"] = pu["size_km"].to_numpy(), do["size_km"].to_numpy()
    out["pu_airport"] = pu["airport"].to_numpy().astype("int8")
    out["do_airport"] = do["airport"].to_numpy().astype("int8")
    pc = pd.to_numeric(df.get("passenger_count", np.nan), errors="coerce")
    out["passenger_count"] = np.asarray(pc, dtype="float32")   # manquant gardé tel quel (LightGBM le gère)
    if leaky:
        out[LEAKY] = df[LEAKY].to_numpy()
    return out


def select(X: pd.DataFrame, groups: list[str], leaky: bool = False) -> list[str]:
    cols = [c for g in groups for c in GROUPS[g]]
    return cols + ([LEAKY] if leaky else [])
