"""Validation statique des requêtes avant exécution (sqlglot, dialecte SQLite).

Accepté : une seule instruction, SELECT / WITH … SELECT / UNION. Refusé : écriture, DDL, PRAGMA, ATTACH,
fonctions dangereuses, et toute référence à une table absente du schéma (message renvoyé au modèle).
"""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}


class GuardError(Exception):
    """Requête refusée avant exécution ; le message explique pourquoi."""


def extract_sql(text: str) -> str:
    """Requête dans une réponse de LLM : bloc ```sql``` s'il existe, sinon à partir du premier SELECT/WITH."""
    # Dernier bloc ```sql ouvert : jusqu'à sa clôture, ou jusqu'à la fin si la réponse a été coupée. (Apparier
    # les ``` deux à deux se trompe dès qu'un bloc reste ouvert : on capterait la prose entre deux blocs.)
    opens = list(re.finditer(r"```(?:sql|sqlite)\b", text, re.I))
    if opens:
        return text[opens[-1].end():].split("```", 1)[0].strip().rstrip(";").strip()
    m = re.findall(r"```\s*(.*?)```", text, re.S)
    if m:
        return m[-1].strip().rstrip(";").strip()
    m = re.search(r"\b(WITH|SELECT)\b.*", text, re.S | re.I)
    return m.group(0).strip().rstrip(";").strip() if m else text.strip()


def check(sql: str, tables: set[str] | None = None) -> str:
    """Renvoie la requête (inchangée) si elle est acceptable, lève GuardError sinon."""
    if not sql.strip():
        raise GuardError("empty query")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.SqlglotError as e:          # ParseError, TokenError (guillemet non fermé)…
        raise GuardError(f"SQL syntax error: {str(e).splitlines()[0][:200]}") from e
    if len(statements) != 1:
        raise GuardError("only one SQL statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise GuardError(f"only read-only SELECT queries are allowed (got {tree.key.upper()})")
    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command,
                             exp.Pragma, exp.Attach, exp.Detach)):
            raise GuardError(f"forbidden statement: {node.key.upper()}")
        if isinstance(node, exp.Anonymous) and str(node.name).lower() in FORBIDDEN_FUNCTIONS:
            raise GuardError(f"forbidden function: {node.name}")
    if tables is not None:
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        known = {t.lower() for t in tables} | ctes
        unknown = sorted({t.name for t in tree.find_all(exp.Table) if t.name and t.name.lower() not in known})
        if unknown:
            raise GuardError(f"unknown table(s): {', '.join(unknown)}. Available tables: {', '.join(sorted(tables))}")
    return sql
