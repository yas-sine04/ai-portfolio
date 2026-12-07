"""Test de bout en bout : ingestion + dbt build (14 modèles, ~47 tests) sur données synthétiques."""
import duckdb
import pandas as pd
import pytest

from pipeline.run import PipelineError, run


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from conftest import write_fixture
    tmp = tmp_path_factory.mktemp("e2e")
    write_fixture(tmp / "raw")
    report = run(tmp / "raw", tmp / "dw.duckdb", full_refresh=True, export_dir=tmp / "marts")
    return tmp, report


def test_dbt_build_passes_all_tests(built):
    _, report = built
    counts = report["dbt"]["counts"]
    assert counts.get("model:success") == 14
    assert counts.get("test:pass", 0) >= 40
    assert not any(k.endswith((":fail", ":error")) for k in counts)


def test_fact_table_reconciles_with_source(built):
    tmp, report = built
    con = duckdb.connect(str(tmp / "dw.duckdb"))  # même config que la connexion dbt du processus
    src = con.execute("select sum(demand) from raw.sales").fetchone()[0]
    fct = con.execute("select sum(units) from marts.fct_sales_daily").fetchone()[0]
    assert src == fct
    assert report["row_counts"]["fct_sales_daily"] == 12 * 420


def test_marts_content(built):
    tmp, _ = built
    abc = pd.read_parquet(tmp / "marts" / "mart_abc_products.parquet")
    assert set(abc["abc_class"]) <= {"A", "B", "C"}
    assert abc.groupby("store_id")["revenue_share"].sum().round(6).eq(1).all()
    uplift = pd.read_parquet(tmp / "marts" / "mart_promo_uplift.parquet")
    assert (uplift["median_uplift"] > 0).all()   # la fixture simule +30 % en promo
    snap = pd.read_parquet(tmp / "marts" / "mart_snap_effect.parquet")
    assert len(snap) == 2 * 3


def test_incremental_run_does_not_duplicate(built):
    tmp, _ = built
    report = run(tmp / "raw", tmp / "dw.duckdb", export_dir=tmp / "marts")
    assert report["ingest"]["sales"]["status"] == "skipped"
    assert report["row_counts"]["fct_sales_daily"] == 12 * 420


def test_corrupted_source_stops_pipeline(tmp_path):
    from conftest import write_fixture
    from pipeline.contracts import ContractViolation
    write_fixture(tmp_path / "raw")
    df = pd.read_parquet(tmp_path / "raw" / "target.parquet")
    pd.concat([df, df.head(1)]).to_parquet(tmp_path / "raw" / "target.parquet")
    with pytest.raises((ContractViolation, PipelineError)):
        run(tmp_path / "raw", tmp_path / "dw.duckdb", export_dir=tmp_path / "marts")
