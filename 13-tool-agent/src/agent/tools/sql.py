"""Outils SQL en lecture seule sur une base DuckDB.

Trois protections indépendantes :
  1. analyse de la requête (sqlglot) : une seule instruction, et uniquement une lecture (SELECT, WITH,
     UNION…) ; toute écriture, création, attachement de fichier ou PRAGMA est refusé ;
  2. connexion DuckDB ouverte en lecture seule, sans accès aux fichiers externes ;
  3. limite de lignes renvoyées et délai maximal d'exécution (la requête est interrompue au-delà).
"""
from __future__ import annotations

import threading
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp

from ..config import SQL_MAX_ROWS, SQL_TIMEOUT_S
from .base import Tool, ToolError

_READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)
_FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command, exp.Merge,
              exp.Pragma, exp.Copy, exp.Attach, exp.Detach, exp.Use, exp.Set, exp.TruncateTable)
_FORBIDDEN_FUNCS = ("read_csv", "read_parquet", "read_json", "read_text", "read_blob", "glob", "sniff_csv")


def check_read_only(query: str) -> None:
    try:
        statements = [s for s in sqlglot.parse(query, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise ToolError(f"requête SQL invalide : {str(e).splitlines()[0][:200]}") from None
    if len(statements) != 1:
        raise ToolError("une seule requête à la fois")
    tree = statements[0]
    if not isinstance(tree, _READ_ROOTS) or any(isinstance(n, _FORBIDDEN) for n in tree.walk()):
        raise ToolError("seules les requêtes de lecture (SELECT) sont autorisées")
    lowered = query.lower()
    if any(f + "(" in lowered.replace(" ", "") for f in _FORBIDDEN_FUNCS):
        raise ToolError("la lecture de fichiers externes est interdite")


class SQLDatabase:
    def __init__(self, path: Path, descriptions: dict[str, str] | None = None):
        self.path = path
        self.descriptions = descriptions or {}
        self.con = duckdb.connect(str(path), read_only=True, config={"enable_external_access": False})

    def schema(self) -> str:
        lines = []
        tables = [r[0] for r in self.con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY 1").fetchall()]
        for t in tables:
            n = self.con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            lines.append(f"Table {t} ({n} lignes)")
            for col, typ in self.con.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_name = ? ORDER BY ordinal_position", [t]).fetchall():
                desc = self.descriptions.get(f"{t}.{col}", "")
                extra = ""
                if typ == "VARCHAR":
                    vals = self.con.execute(f'SELECT DISTINCT "{col}" FROM "{t}" ORDER BY 1 LIMIT 6').fetchall()
                    if len(vals) <= 5:
                        extra = " ; valeurs : " + ", ".join(repr(v[0]) for v in vals)
                lines.append(f"  - {col} ({typ}){' : ' + desc if desc else ''}{extra}")
        return "\n".join(lines)

    def query(self, sql: str) -> tuple[list[str], list[tuple], bool]:
        check_read_only(sql)
        timer = threading.Timer(SQL_TIMEOUT_S, self.con.interrupt)
        timer.start()
        try:
            cur = self.con.execute(sql)
            rows = cur.fetchmany(SQL_MAX_ROWS + 1)
            cols = [d[0] for d in cur.description]
        except duckdb.InterruptException:
            raise ToolError(f"requête interrompue après {SQL_TIMEOUT_S} s") from None
        except duckdb.Error as e:
            raise ToolError(f"erreur DuckDB : {str(e).splitlines()[0][:300]}") from None
        finally:
            timer.cancel()
        return cols, rows[:SQL_MAX_ROWS], len(rows) > SQL_MAX_ROWS


def format_table(cols, rows, truncated) -> str:
    def fmt(v):
        return f"{v:.12g}" if isinstance(v, float) else str(v)  # 6 chiffres tronquaient les sommes au dollar
    out = [" | ".join(cols)] + [" | ".join(fmt(v) for v in r) for r in rows]
    if truncated:
        out.append(f"[… résultat limité à {SQL_MAX_ROWS} lignes : agrégez ou filtrez]")
    if not rows:
        out.append("(aucune ligne)")
    return "\n".join(out)


def make_sql_tools(db: SQLDatabase) -> list[Tool]:
    return [
        Tool("sql_schema", "Décrit les tables de la base de données (colonnes, types, valeurs possibles). "
             "À appeler avant d'écrire une requête SQL.",
             {"type": "object", "properties": {}, "required": []}, lambda: db.schema()),
        Tool("sql_requete", "Exécute une requête SQL de lecture (dialecte DuckDB) sur la base de données des "
             f"clients et renvoie au plus {SQL_MAX_ROWS} lignes. Calculez les agrégats (COUNT, AVG, SUM…) en SQL.",
             {"type": "object", "properties": {"requete": {"type": "string", "description": "requête SELECT"}},
              "required": ["requete"]}, lambda requete: format_table(*db.query(requete))),
    ]
