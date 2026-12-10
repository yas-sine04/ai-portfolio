"""Initialisation du stockage objet (Garage, compatible S3) par son API d'administration : idempotente.

Trois buckets, une clé par service, chacune limitée à ce dont le service a besoin :
    lac         ingestion : lecture-écriture ; pipeline : lecture
    evenements  service de prédiction : écriture seule ; pipeline : lecture
    mlflow      serveur MLflow : lecture-écriture (les clients passent par lui, sans clé de stockage)
Les clés sont générées par `make secrets` (deploy/.env), jamais versionnées.
"""
from __future__ import annotations

import os
import time

import httpx

BUCKETS = ["lac", "evenements", "mlflow"]
GRANTS = {   # clé -> {bucket: (lecture, écriture)}
    "ingestion": {"lac": (True, True)},
    "api": {"evenements": (False, True)},
    "pipeline": {"lac": (True, False), "evenements": (True, False)},
    "mlflow": {"mlflow": (True, True)},
}


def keys_from_env() -> dict[str, tuple[str, str]]:
    return {name: (os.environ[f"CLE_{name.upper()}_ID"], os.environ[f"CLE_{name.upper()}_SECRET"]) for name in GRANTS}


def setup(admin_url: str, token: str, keys: dict[str, tuple[str, str]], capacity: int = 20_000_000_000,
          log=print, transport: httpx.BaseTransport | None = None) -> dict:
    api = httpx.Client(base_url=admin_url.rstrip("/") + "/v2", headers={"Authorization": f"Bearer {token}"},
                       timeout=30, transport=transport)
    for attempt in range(60):                                   # Garage peut démarrer après nous
        try:
            status = api.get("/GetClusterStatus").raise_for_status().json()
            break
        except httpx.HTTPError:
            if attempt == 59:
                raise
            time.sleep(2)
    layout = api.get("/GetClusterLayout").raise_for_status().json()
    if not layout["roles"]:
        node = status["nodes"][0]["id"]
        api.post("/UpdateClusterLayout", json={"roles": [{"id": node, "zone": "local", "capacity": capacity,
                                                          "tags": []}]}).raise_for_status()
        api.post("/ApplyClusterLayout", json={"version": layout["version"] + 1}).raise_for_status()
        log("disposition du nœud appliquée")
    ids = {}
    for b in BUCKETS:
        r = api.get("/GetBucketInfo", params={"globalAlias": b})
        if r.status_code == 404:
            r = api.post("/CreateBucket", json={"globalAlias": b})
            log(f"bucket créé : {b}")
        ids[b] = r.raise_for_status().json()["id"]
    for name, (key_id, secret) in keys.items():
        r = api.get("/GetKeyInfo", params={"id": key_id})
        if r.status_code in (400, 404):
            api.post("/ImportKey", json={"accessKeyId": key_id, "secretAccessKey": secret,
                                         "name": name}).raise_for_status()
            log(f"clé importée : {name}")
        else:
            r.raise_for_status()
        for b in BUCKETS:                    # droits exacts : tout retirer, puis accorder le nécessaire
            api.post("/DenyBucketKey", json={"bucketId": ids[b], "accessKeyId": key_id, "permissions": {
                "read": True, "write": True, "owner": True}}).raise_for_status()
            read, write = GRANTS[name].get(b, (False, False))
            if read or write:
                api.post("/AllowBucketKey", json={"bucketId": ids[b], "accessKeyId": key_id, "permissions": {
                    "read": read, "write": write, "owner": False}}).raise_for_status()
    return {"buckets": ids, "cles": sorted(keys)}
