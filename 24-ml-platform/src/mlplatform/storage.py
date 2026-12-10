"""Stockage objet : un bucket S3 (Garage dans la pile, S3 en nuage) ou un dossier local, derrière la même interface.

Chaque service reçoit sa propre clé, limitée à ce dont il a besoin (voir deploy/docker-compose.yml) :
le service de prédiction peut écrire des événements mais pas les relire, le pipeline lit sans écrire.
"""
from __future__ import annotations

import io
import shutil
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from . import config


class Store:
    def __init__(self, uri: str, endpoint: str | None = None):
        u = urlparse(uri)
        self.uri = uri
        if u.scheme == "s3":
            import boto3
            from botocore.config import Config
            self.bucket, self.prefix = u.netloc, u.path.strip("/")
            self.s3 = boto3.client("s3", endpoint_url=endpoint or config.S3_ENDPOINT or None,
                                   config=Config(retries={"max_attempts": 5, "mode": "standard"}))
            self.root = None
        elif u.scheme == "file":
            self.root = Path(u.path)
        else:
            raise ValueError(f"stockage non pris en charge : {uri}")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_bytes(self, key: str, data: bytes) -> None:
        if self.root is None:
            self.s3.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)
        else:
            path = self.root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)                        # jamais de fichier à moitié écrit visible

    def get_bytes(self, key: str) -> bytes:
        if self.root is None:
            return self.s3.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()
        return (self.root / key).read_bytes()

    def put_file(self, path: Path, key: str) -> None:
        if self.root is None:
            self.s3.upload_file(str(path), self.bucket, self._key(key))
        else:
            dest = self.root / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)

    def get_file(self, key: str, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        if self.root is None:
            self.s3.download_file(self.bucket, self._key(key), str(tmp))
        else:
            shutil.copyfile(self.root / key, tmp)
        tmp.replace(path)
        return path

    def list(self, prefix: str = "") -> list[str]:
        if self.root is None:
            keys, token = [], None
            while True:
                kw = {"Bucket": self.bucket, "Prefix": self._key(prefix)}
                if token:
                    kw["ContinuationToken"] = token
                r = self.s3.list_objects_v2(**kw)
                skip = len(self.prefix) + 1 if self.prefix else 0
                keys += [o["Key"][skip:] for o in r.get("Contents", [])]
                if not r.get("IsTruncated"):
                    return sorted(keys)
                token = r["NextContinuationToken"]
        base = self.root / prefix if prefix and (self.root / prefix).is_dir() else self.root
        if not base.exists():
            return []
        keys = [p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file()]
        return sorted(k for k in keys if k.startswith(prefix) and not k.endswith(".tmp"))

    def exists(self, key: str) -> bool:
        return key in self.list(key)

    def delete(self, key: str) -> None:
        if self.root is None:
            self.s3.delete_object(Bucket=self.bucket, Key=self._key(key))
        else:
            (self.root / key).unlink(missing_ok=True)

    def put_parquet(self, df: pd.DataFrame, key: str) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.put_bytes(key, buf.getvalue())

    def read_parquet(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.get_bytes(key)))


def lake() -> Store:
    return Store(config.LAKE_URI)


def events() -> Store:
    return Store(config.EVENTS_URI)
