import sqlite3

import pytest

from analyst import db, guard

TABLES = {"customer", "order"}


@pytest.mark.parametrize("sql", [
    "DELETE FROM customer", "DROP TABLE customer", "UPDATE customer SET name = 'x'",
    "INSERT INTO customer VALUES (9, 'x', 'y', 'z')", "PRAGMA table_info(customer)",
    "ATTACH DATABASE '/tmp/x.db' AS x", "SELECT 1; DROP TABLE customer", "SELECT load_extension('evil')",
    "CREATE TABLE t AS SELECT 1", "VACUUM", "SELECT * FROM secrets", ""])
def test_guard_rejects(sql):
    with pytest.raises(guard.GuardError):
        guard.check(sql, TABLES)


@pytest.mark.parametrize("sql", [
    "SELECT name FROM customer WHERE city = 'Paris'",
    'SELECT c.name, SUM(o.amount) FROM customer c JOIN "order" o ON o.customer_id = c.id GROUP BY c.name',
    "WITH t AS (SELECT city, COUNT(*) n FROM customer GROUP BY city) SELECT city FROM t ORDER BY n DESC LIMIT 1",
    "SELECT name FROM customer UNION SELECT city FROM customer",
    "SELECT `Order Date` FROM `order`"])
def test_guard_accepts(sql):
    assert guard.check(sql, TABLES) == sql


def test_extract_sql():
    assert guard.extract_sql("Reasoning...\n```sql\nSELECT 1;\n```") == "SELECT 1"
    assert guard.extract_sql("```sql\nSELECT 1\n```\nbetter:\n```sql\nSELECT 2\n```") == "SELECT 2"
    assert guard.extract_sql("The answer is SELECT name FROM t;") == "SELECT name FROM t"


def test_database_is_read_only_even_without_guard(shop_db):
    con = db.connect(shop_db)
    for sql in ["DELETE FROM customer", "ATTACH DATABASE ':memory:' AS m", "PRAGMA writable_schema = 1"]:
        with pytest.raises(db.QueryError):
            db.execute(con, sql)
    assert sqlite3.connect(shop_db).execute("SELECT COUNT(*) FROM customer").fetchone()[0] == 3


def test_execute_rows_cap_and_timeout(shop_db):
    con = db.connect(shop_db)
    r = db.execute(con, "SELECT name FROM customer ORDER BY id", max_rows=2)
    assert r.columns == ["name"] and r.rows == [("Alice",), ("Bob",)] and r.truncated
    slow = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    with pytest.raises(db.QueryError, match="timed out"):
        db.execute(con, slow, timeout_s=0.3)
    assert db.execute(con, "SELECT 1").rows == [(1,)]       # la connexion reste utilisable


def test_extract_sql_unclosed_last_block_and_prose_between_blocks():
    from analyst.guard import extract_sql
    text = "Draft:\n```sql\nSELECT 1\n```\nThen I refine for these transactions.\n\n```sql\nSELECT SUM(t.amount) FROM t"
    assert extract_sql(text) == "SELECT SUM(t.amount) FROM t"         # réponse coupée : bloc non fermé
    assert extract_sql("```sql\nSELECT a FROM b;\n```\nDone.") == "SELECT a FROM b"
    assert extract_sql("Answer:\nSELECT x FROM y;") == "SELECT x FROM y"


def test_unterminated_identifier_is_refused_not_crashing():
    import pytest
    from analyst.guard import GuardError, check
    with pytest.raises(GuardError):
        check("SELECT `amount FROM trans")
