"""Orchestration : ingestion -> dbt build (modèles + tests) -> exports + rapport.

Usage :
    python -m pipeline.run                      # pipeline complet
    python -m pipeline.run --full-refresh       # reconstruit aussi la table incrémentale
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import duckdb
from dbt.cli.main import dbtRunner

from .ingest import ingest

PROJECT = Path(__file__).resolve().parents[1]
DBT_DIR = PROJECT / "retail_dw"
REPO = PROJECT.parent
DEFAULT_RAW = REPO / "data" / "raw" / "m5"
DEFAULT_DB = REPO / "data" / "processed" / "retail_dw.duckdb"
MARTS = ["dim_date", "dim_stores", "dim_products", "mart_store_weekly", "mart_promo_uplift",
         "mart_abc_products", "mart_snap_effect"]

log = logging.getLogger("pipeline")


class PipelineError(RuntimeError):
    pass


def dbt_build(db_path: Path, full_refresh: bool = False) -> dict:
    os.environ["RETAIL_DW_PATH"] = str(db_path)
    args = ["build", "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR), "--quiet"]
    if full_refresh:
        args.append("--full-refresh")
    res = dbtRunner().invoke(args)
    run_results = DBT_DIR / "target" / "run_results.json"
    if res.exception is not None or not run_results.exists():
        raise PipelineError(f"dbt n'a pas pu s'exécuter : {res.exception}")
    results = json.loads(run_results.read_text())["results"]
    counts: dict[str, int] = {}
    failures = []
    for r in results:
        kind = r["unique_id"].split(".")[0]
        key = f"{kind}:{r['status']}"
        counts[key] = counts.get(key, 0) + 1
        if r["status"] in {"error", "fail"}:
            failures.append({"node": r["unique_id"], "status": r["status"], "message": r.get("message")})
        if r["status"] == "warn":
            log.warning("dbt warn : %s (%s)", r["unique_id"], r.get("failures"))
    if not res.success or failures:
        raise PipelineError(f"dbt build en échec : {failures or res.exception}")
    return {"counts": counts, "elapsed_s": round(sum(r["execution_time"] for r in results), 1)}


def export_marts(db_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))  # même config que la connexion dbt du processus
    sizes = {}
    for m in MARTS:
        con.execute(f"COPY marts.{m} TO '{(out_dir / f'{m}.parquet').as_posix()}' (FORMAT parquet)")
        sizes[m] = con.execute(f"SELECT count(*) FROM marts.{m}").fetchone()[0]
    sizes["fct_sales_daily"] = con.execute("SELECT count(*) FROM marts.fct_sales_daily").fetchone()[0]
    con.close()
    return sizes


def run(raw_dir: Path = DEFAULT_RAW, db_path: Path = DEFAULT_DB, full_refresh: bool = False,
        export_dir: Path | None = None) -> dict:
    t0 = time.time()
    report = {}
    t = time.time()
    report["ingest"] = ingest(raw_dir, db_path, force=full_refresh)
    report["ingest_s"] = round(time.time() - t, 1)
    t = time.time()
    report["dbt"] = dbt_build(db_path, full_refresh)
    report["dbt_s"] = round(time.time() - t, 1)
    report["row_counts"] = export_marts(db_path, export_dir or db_path.parent / "marts")
    report["total_s"] = round(time.time() - t0, 1)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s",
                        datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--full-refresh", action="store_true")
    a = p.parse_args()
    report = run(a.raw_dir, a.db, a.full_refresh)
    (PROJECT / "reports" / "pipeline_report.json").write_text(json.dumps(report, indent=2, default=str))
    log.info("Pipeline terminé en %.1f s", report["total_s"])
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
