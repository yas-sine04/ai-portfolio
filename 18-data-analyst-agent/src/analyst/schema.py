"""Description d'une base pour le LLM, et repérage des valeurs citées dans la question.

Deux représentations :
- ``ddl`` : les CREATE TABLE bruts (ce que fournit le gabarit officiel de BIRD, utilisé par la référence) ;
- ``rich`` : une ligne par colonne avec type, clés, description (fichiers database_description de BIRD
  quand ils existent) et quelques valeurs réelles. Les valeurs montrent au modèle le format exact
  ('Locally funded', '1998-03-01', 'F'…), ce qui manque le plus aux petits modèles.

``ValueIndex`` retrouve dans la base les valeurs textuelles citées par la question : « écoles financées
localement » devient ``schools.FundingType = 'Locally funded'``.
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

N_EXAMPLES = 3
MAX_VALUE_CHARS = 40
INDEX_MAX_DISTINCT = 20000      # colonnes texte au-delà : identifiants, textes libres → non indexées
INDEX_MAX_VALUE_CHARS = 60
CATEGORICAL_MAX = 200          # au-delà, un mot isolé n'est retenu que s'il porte une majuscule


def q(name: str) -> str:
    """Identifiant SQLite entre guillemets (noms avec espaces, tirets, parenthèses dans BIRD)."""
    return '"' + name.replace('"', '""') + '"'


@dataclass
class Column:
    name: str
    type: str
    pk: bool = False
    description: str = ""
    examples: list[str] = field(default_factory=list)


@dataclass
class Table:
    name: str
    columns: list[Column]
    foreign_keys: list[tuple[str, str, str]]       # (colonne, table cible, colonne cible)
    n_rows: int = 0


@dataclass
class Schema:
    db_id: str
    tables: list[Table]
    ddl: str

    @property
    def table_names(self) -> set[str]:
        return {t.name for t in self.tables}

    def rich(self, tables: set[str] | None = None) -> str:
        out = []
        for t in self.tables:
            if tables is not None and t.name not in tables:
                continue
            out.append(f"Table {q(t.name)} ({t.n_rows} rows)")
            fk = {c: f"{tt}.{tc}" for c, tt, tc in t.foreign_keys}
            for c in t.columns:
                bits = [c.type or "ANY"]
                if c.pk:
                    bits.append("primary key")
                if c.name in fk:
                    bits.append(f"references {fk[c.name]}")
                line = f"  - {q(c.name)} {', '.join(bits)}"
                if c.description:
                    line += f" -- {c.description}"
                if c.examples:
                    line += " | e.g. " + ", ".join(c.examples)
                out.append(line)
        return "\n".join(out)


def _clean(text: str, limit: int = 160) -> str:
    text = " ".join(str(text or "").replace("﻿", "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _descriptions(desc_dir: Path, table: str) -> dict[str, str]:
    """{colonne: description} depuis database_description/<table>.csv (BIRD), en tolérant les encodages."""
    p = desc_dir / f"{table}.csv"
    if not p.exists():
        return {}
    for enc in ("utf-8-sig", "latin-1"):
        try:
            rows = list(csv.DictReader(p.read_text(encoding=enc).splitlines()))
            break
        except UnicodeDecodeError:
            continue
    out = {}
    for r in rows:
        r = {(k or "").strip().lower(): (v or "") for k, v in r.items()}
        col = r.get("original_column_name", "").strip()
        parts = [r.get("column_description", "").strip()]
        vd = r.get("value_description", "").strip()
        if vd:
            parts.append(f"values: {vd}")
        if col:
            out[col.lower()] = _clean("; ".join(p for p in parts if p))
    return out


def _fmt(v) -> str:
    s = str(v)
    s = s if len(s) <= MAX_VALUE_CHARS else s[: MAX_VALUE_CHARS - 1] + "…"
    return f"'{s}'" if isinstance(v, str) else s


def load_schema(con: sqlite3.Connection, db_id: str, desc_dir: Path | None = None) -> Schema:
    tables = []
    names = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    ddl = "\n\n".join(r[0] for r in con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
        "ORDER BY rowid"))
    for name in names:
        desc = _descriptions(desc_dir, name) if desc_dir else {}
        cols = []
        for _, cname, ctype, _, _, pk in con.execute(f"PRAGMA table_info({q(name)})"):
            ex = [r[0] for r in con.execute(
                f"SELECT DISTINCT {q(cname)} FROM {q(name)} WHERE {q(cname)} IS NOT NULL "
                f"AND {q(cname)} != '' LIMIT {N_EXAMPLES}")]
            cols.append(Column(cname, ctype, bool(pk), desc.get(cname.lower(), ""), [_fmt(v) for v in ex]))
        fks = [(r[3], r[2], r[4] or "") for r in con.execute(f"PRAGMA foreign_key_list({q(name)})")]
        n = con.execute(f"SELECT COUNT(*) FROM {q(name)}").fetchone()[0]
        tables.append(Table(name, cols, fks, n))
    return Schema(db_id, tables, ddl)


# --------------------------------------------------------------------------- valeurs citées
def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


class ValueIndex:
    """Valeurs textuelles courtes de la base, normalisées → (table, colonne, valeur exacte)."""

    def __init__(self, entries: dict[str, list[list[str]]]):
        self.entries = entries
        self.max_len = max((len(k.split()) for k in entries), default=0)

    @classmethod
    def build(cls, con: sqlite3.Connection, schema: Schema) -> "ValueIndex":
        entries: dict[str, list[list[str]]] = {}
        for t in schema.tables:
            for c in t.columns:
                if "char" not in c.type.lower() and "text" not in c.type.lower() and c.type:
                    continue
                n = con.execute(f"SELECT COUNT(DISTINCT {q(c.name)}) FROM {q(t.name)}").fetchone()[0]
                if n == 0 or n > INDEX_MAX_DISTINCT:
                    continue
                for (v,) in con.execute(f"SELECT DISTINCT {q(c.name)} FROM {q(t.name)} WHERE typeof({q(c.name)}) = 'text' "
                                        f"AND length({q(c.name)}) BETWEEN 2 AND {INDEX_MAX_VALUE_CHARS}"):
                    k = norm(v)
                    if k and not k.isdigit():
                        entries.setdefault(k, []).append([t.name, c.name, v, n])
        return cls(entries)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.entries, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> "ValueIndex":
        return cls(json.loads(path.read_text()))

    def find(self, text: str, max_hits: int = 12, max_per_value: int = 3) -> list[tuple[str, str, str]]:
        """Valeurs dont la forme normalisée apparaît telle quelle (suite de mots) dans le texte, les plus
        longues d'abord. Un mot isolé est écarté s'il a moins de 4 lettres, ou s'il tombe dans une colonne
        à plus de 200 valeurs distinctes (noms de personnes, titres…) sans majuscule dans la question :
        « best » ne doit pas désigner M. Best."""
        capitalized = {norm(w) for w in re.findall(r"\b[A-Z][\w'-]*", text)}
        words = norm(text).split()
        hits, seen = [], set()
        for n in range(min(self.max_len, 6), 0, -1):
            for i in range(len(words) - n + 1):
                k = " ".join(words[i:i + n])
                if k in seen or (n == 1 and len(k) < 4) or k not in self.entries:
                    continue
                seen.add(k)
                kept = [e for e in self.entries[k]
                        if n > 1 or len(e) < 4 or e[3] <= CATEGORICAL_MAX or k in capitalized]
                for e in kept[:max_per_value]:
                    hits.append(tuple(e[:3]))
        return hits[:max_hits]
