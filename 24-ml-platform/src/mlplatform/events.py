"""Journal des événements du service : chaque prédiction et chaque durée réelle, écrites par lots dans le stockage.

C'est la matière première de la boucle : la porte de promotion évalue le candidat sur les courses que le
champion a réellement servies, avec leur durée réelle. Un lot = un fichier Parquet, jamais réécrit.
"""
from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime

import pandas as pd

from . import config
from .storage import Store

KINDS = ("predictions", "retours")


class EventLog:
    def __init__(self, store: Store | None, flush_n: int = config.FLUSH_N, flush_s: float = config.FLUSH_S):
        self.store, self.flush_n, self.flush_s = store, flush_n, flush_s
        self.buffers: dict[str, list[dict]] = {k: [] for k in KINDS}
        self.lock = threading.Lock()
        self.written = {k: 0 for k in KINDS}
        self.failures = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def add(self, kind: str, rows: list[dict]) -> None:
        if self.store is None:
            return
        with self.lock:
            self.buffers[kind].extend(rows)
            full = len(self.buffers[kind]) >= self.flush_n
        if full:
            self.flush()

    def flush(self) -> int:
        if self.store is None:
            return 0
        n = 0
        with self.lock:
            batches = {k: v for k, v in self.buffers.items() if v}
            self.buffers = {k: [] for k in KINDS}
        now = datetime.now(UTC)
        for kind, rows in batches.items():
            key = f"{kind}/date={now:%Y-%m-%d}/{now:%H%M%S}-{uuid.uuid4().hex[:8]}.parquet"
            try:
                self.store.put_parquet(pd.DataFrame(rows), key)
                self.written[kind] += len(rows)
                n += len(rows)
            except Exception:  # noqa: BLE001 - le stockage indisponible ne doit pas couper les prédictions
                self.failures += 1
                with self.lock:                      # on garde le lot pour la prochaine tentative
                    self.buffers[kind] = rows + self.buffers[kind]
        return n

    def start(self) -> EventLog:
        def loop():
            while not self._stop.wait(self.flush_s):
                self.flush()
        self._thread = threading.Thread(target=loop, daemon=True, name="journal-evenements")
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.flush()


def read(store: Store, kind: str) -> pd.DataFrame:
    keys = [k for k in store.list(f"{kind}/") if k.endswith(".parquet")]
    if not keys:
        return pd.DataFrame()
    return pd.concat([store.read_parquet(k) for k in keys], ignore_index=True)


def labelled(store: Store, days: int = config.EVAL_DAYS) -> pd.DataFrame:
    """Prédictions servies dont la durée réelle est revenue, sur les `days` derniers jours (temps des courses)."""
    preds, fb = read(store, "predictions"), read(store, "retours")
    if preds.empty or fb.empty:
        return pd.DataFrame()
    fb = fb.drop_duplicates("id", keep="last").rename(columns={"duree_reelle_min": "duration_min"})
    df = preds.merge(fb[["id", "duration_min"]], on="id", how="inner")
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    last = df["pickup_datetime"].max()
    df = df[df["pickup_datetime"] > last - pd.Timedelta(days=days)]
    return df.sort_values("pickup_datetime").reset_index(drop=True)


def wall_clock() -> str:
    """Horloge du service (UTC), distincte du temps des courses rejouées."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")

