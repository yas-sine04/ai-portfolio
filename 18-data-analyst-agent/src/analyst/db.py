"""Accès SQLite en lecture seule, avec défense en profondeur.

Même si une requête dangereuse passait la validation (guard.py), la base la refuserait :
1. ouverture en mode lecture seule (URI ``mode=ro``) ;
2. autorisateur SQLite : seules la lecture, la sélection et les fonctions sont permises (pas d'ATTACH,
   de PRAGMA, d'écriture, de création d'objets) ;
3. délai maximal par requête (gestionnaire de progression) et nombre de lignes plafonné.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import MAX_ROWS, SQL_TIMEOUT_S

_ALLOWED = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION}
_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)   # CTE récursives (WITH RECURSIVE)
_ALLOWED.add(_RECURSIVE)
_FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}


class QueryError(Exception):
    """Erreur d'exécution présentée au modèle pour qu'il corrige sa requête."""


@dataclass
class Result:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    elapsed_s: float = 0.0


def _authorizer(action, arg1, arg2, dbname, source):
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _FORBIDDEN_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def execute(con: sqlite3.Connection, sql: str, timeout_s: float = SQL_TIMEOUT_S, max_rows: int = MAX_ROWS) -> Result:
    """Exécute une requête déjà validée. Lève QueryError (message court, utile au modèle)."""
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    con.set_authorizer(_authorizer)
    t0 = time.perf_counter()
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        cols = [d[0] for d in cur.description or []]
    except sqlite3.OperationalError as e:
        msg = str(e)
        if "interrupted" in msg:
            msg = f"query timed out after {timeout_s:.0f} s (simplify it or add filters)"
        raise QueryError(msg) from e
    except sqlite3.DatabaseError as e:
        raise QueryError(str(e)) from e
    finally:
        con.set_progress_handler(None, 0)
        con.set_authorizer(None)
    return Result(cols, rows[:max_rows], len(rows) > max_rows, time.perf_counter() - t0)
