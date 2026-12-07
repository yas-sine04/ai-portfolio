"""Ingestion : fichiers bruts -> schéma `raw` de DuckDB, avec contrats et journal de chargement.

Idempotent : un fichier déjà chargé (même empreinte) n'est pas rechargé.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from .contracts import CONTRACTS, check_contract

log = logging.getLogger("pipeline.ingest")


def file_fingerprint(path: Path) -> str:
    """Empreinte rapide : taille + hash des 4 premiers et 4 derniers Mo."""
    h = hashlib.sha256(str(path.stat().st_size).encode())
    with path.open("rb") as f:
        h.update(f.read(4 << 20))
        f.seek(max(0, path.stat().st_size - (4 << 20)))
        h.update(f.read())
    return h.hexdigest()[:16]


def parse_holidays(text: str) -> list[tuple[str, str]]:
    """Format source : 'Nom=date1,date2/Nom2=date3'."""
    rows = []
    for chunk in filter(None, text.strip().split("/")):
        name, dates = chunk.split("=", 1)
        rows += [(d.strip(), name.strip()) for d in dates.split(",") if d.strip()]
    return rows


def ingest(raw_dir: Path, db_path: Path, force: bool = False) -> dict:
    raw_dir, db_path = Path(raw_dir), Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    con.execute("""CREATE TABLE IF NOT EXISTS raw._ingestion_log (
        table_name VARCHAR, source_file VARCHAR, fingerprint VARCHAR, row_count BIGINT,
        loaded_at TIMESTAMP)""")
    summary = {}
    for c in CONTRACTS:
        path = raw_dir / c.file
        if not path.exists():
            raise FileNotFoundError(path)
        fp = file_fingerprint(path)
        already = con.execute("SELECT 1 FROM raw._ingestion_log WHERE table_name = ? AND fingerprint = ?",
                              [c.name, fp]).fetchone()
        if already and not force:
            log.info("%-7s inchangé (empreinte %s), ignoré", c.name, fp)
            summary[c.name] = {"status": "skipped"}
            continue
        stats = check_contract(con, path.as_posix(), c)
        cols = ", ".join(f'"{k}"::VARCHAR AS "{k}"' if v == "text" else f'"{k}"' for k, v in c.columns.items())
        con.execute(f"CREATE OR REPLACE TABLE raw.{c.name} AS SELECT {cols} FROM read_parquet('{path.as_posix()}')")
        con.execute("INSERT INTO raw._ingestion_log VALUES (?, ?, ?, ?, ?)",
                    [c.name, c.file, fp, stats["rows"], datetime.now(timezone.utc).replace(tzinfo=None)])
        log.info("%-7s chargé : %s lignes", c.name, f"{stats['rows']:,}")
        summary[c.name] = {"status": "loaded", **stats}

    hol = parse_holidays((raw_dir / "calendar-holidays.txt").read_text())
    con.execute("CREATE OR REPLACE TABLE raw.holidays (holiday_date DATE, holiday_name VARCHAR)")
    con.executemany("INSERT INTO raw.holidays VALUES (?, ?)", hol)
    summary["holidays"] = {"status": "loaded", "rows": len(hol)}
    con.close()
    return summary
