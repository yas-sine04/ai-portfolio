"""Journal d'usage (SQLite) : une ligne par requête, pour suivre volume, latence, tokens, coût et refus.

Par respect de la vie privée, la question elle-même n'est pas stockée : seulement sa longueur et une
empreinte (pour repérer les questions fréquentes sans conserver leur texte).
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS requests (
    ts REAL, question_hash TEXT, question_len INTEGER, refused INTEGER, n_cited INTEGER,
    prompt_tokens INTEGER, completion_tokens INTEGER, retrieval_ms REAL, total_ms REAL, cost_eur REAL)"""


class UsageLog:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(SCHEMA)

    def record(self, question: str, refused: bool, n_cited: int, prompt_tokens: int, completion_tokens: int,
               retrieval_ms: float, total_ms: float, cost_eur: float = 0.0) -> None:
        h = hashlib.sha256(question.strip().lower().encode()).hexdigest()[:16]
        with self._lock:
            self.db.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (time.time(), h, len(question), int(refused), n_cited, prompt_tokens,
                             completion_tokens, retrieval_ms, total_ms, cost_eur))
            self.db.commit()

    def summary(self) -> dict:
        with self._lock:
            row = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(refused),0), COALESCE(SUM(prompt_tokens),0),"
                " COALESCE(SUM(completion_tokens),0), COALESCE(AVG(total_ms),0), COALESCE(SUM(cost_eur),0)"
                " FROM requests").fetchone()
            lat = [r[0] for r in self.db.execute("SELECT total_ms FROM requests ORDER BY total_ms")]
        n = row[0]
        return {"requests": n, "refusal_rate": round(row[1] / n, 4) if n else 0.0,
                "prompt_tokens": row[2], "completion_tokens": row[3],
                "latency_mean_ms": round(row[4], 1),
                "latency_p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else 0.0,
                "cost_eur": round(row[5], 6)}
