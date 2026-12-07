"""Contrats de données : schéma attendu de chaque fichier source, vérifié AVANT le chargement.

Un fichier qui ne respecte pas son contrat est rejeté : on préfère un pipeline qui s'arrête
à un entrepôt silencieusement corrompu.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import duckdb


@dataclass(frozen=True)
class Contract:
    name: str
    file: str
    columns: dict[str, str]                 # colonne -> famille de type attendue
    not_null: tuple[str, ...] = ()
    min_rows: int = 1
    unique_key: tuple[str, ...] = field(default_factory=tuple)


CONTRACTS = [
    Contract("items", "static.parquet",
             {"item_id": "text", "sku_id": "text", "dept_id": "text", "cat_id": "text",
              "store_id": "text", "state_id": "text"},
             not_null=("item_id", "store_id", "dept_id"), unique_key=("item_id",)),
    Contract("sales", "target.parquet",
             {"item_id": "text", "timestamp": "timestamp", "demand": "number"},
             not_null=("item_id", "timestamp", "demand"), unique_key=("item_id", "timestamp")),
    Contract("prices", "temporal.parquet",
             {"item_id": "text", "timestamp": "timestamp", "snap_CA": "number", "snap_TX": "number",
              "snap_WI": "number", "sell_price": "number"},
             not_null=("item_id", "timestamp")),
]

TYPE_FAMILIES = {
    "text": ("VARCHAR", "ENUM"),
    "timestamp": ("TIMESTAMP", "DATE"),
    "number": ("FLOAT", "DOUBLE", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "UTINYINT", "USMALLINT",
               "UINTEGER", "UBIGINT", "DECIMAL", "HUGEINT"),
}


class ContractViolation(Exception):
    pass


def check_contract(con: duckdb.DuckDBPyConnection, path: str, c: Contract, check_unique: bool = True) -> dict:
    """Vérifie colonnes, types, nullité, volume et unicité. Retourne des statistiques."""
    rel = f"read_parquet('{path}')"
    schema = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()}
    errors = []
    for col, family in c.columns.items():
        if col not in schema:
            errors.append(f"colonne manquante : {col}")
        elif not schema[col].upper().startswith(TYPE_FAMILIES[family]):
            errors.append(f"type de {col} = {schema[col]}, attendu {family}")
    if errors:
        raise ContractViolation(f"[{c.name}] " + " ; ".join(errors))

    n = con.execute(f"SELECT count(*) FROM {rel}").fetchone()[0]
    if n < c.min_rows:
        raise ContractViolation(f"[{c.name}] {n} lignes < minimum {c.min_rows}")
    nulls = {}
    if c.not_null:
        exprs = ", ".join(f"count(*) FILTER (WHERE \"{col}\" IS NULL)" for col in c.not_null)
        nulls = dict(zip(c.not_null, con.execute(f"SELECT {exprs} FROM {rel}").fetchone()))
        bad = {k: v for k, v in nulls.items() if v}
        if bad:
            raise ContractViolation(f"[{c.name}] valeurs nulles interdites : {bad}")
    dups = 0
    if check_unique and c.unique_key:
        key = ", ".join(f'"{k}"' for k in c.unique_key)
        dups = con.execute(f"SELECT count(*) - count(DISTINCT ({key})) FROM {rel}").fetchone()[0]
        if dups:
            raise ContractViolation(f"[{c.name}] {dups} doublons sur la clé {c.unique_key}")
    return {"rows": int(n), "duplicates": int(dups)}
