import sqlite3
from pathlib import Path

import pytest


@pytest.fixture
def shop_db(tmp_path: Path) -> Path:
    """Petite base : clients, commandes (clé étrangère), une colonne au nom à espaces."""
    p = tmp_path / "shop.sqlite"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT, segment TEXT);
        CREATE TABLE "order" (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id),
                              amount REAL, "Order Date" TEXT);
        INSERT INTO customer VALUES (1, 'Alice', 'Paris', 'Small Business'), (2, 'Bob', 'Lyon', 'Consumer'),
                                    (3, 'Chloé', 'Paris', 'Consumer');
        INSERT INTO "order" VALUES (1, 1, 120.5, '2024-01-03'), (2, 1, 80.0, '2024-02-10'),
                                   (3, 2, 42.0, '2024-02-11'), (4, 3, 300.0, '2024-03-01');
    """)
    con.commit()
    con.close()
    (tmp_path / "database_description").mkdir()
    (tmp_path / "database_description" / "customer.csv").write_text(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        "segment,,customer segment,text,\"Consumer, Small Business\"\n", encoding="utf-8-sig")
    return p
