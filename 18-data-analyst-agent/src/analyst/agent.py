"""L'agent : question → requête SQL vérifiée et exécutée, avec correction sur erreur.

Boucle (au plus MAX_ATTEMPTS appels au LLM) :
1. prompt = schéma annoté + valeurs de la base citées dans la question + indice éventuel + question ;
2. la requête extraite passe la validation statique (guard.py), sinon l'erreur est renvoyée au modèle ;
3. elle est exécutée en lecture seule (db.py) ; une erreur SQLite, ou un résultat vide, est renvoyé
   au modèle avec une consigne de correction. Un résultat non vide termine la boucle.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import db, guard
from .config import MAX_ATTEMPTS, PROMPT_VERSION
from .llm import LLM
from .schema import Schema, ValueIndex, load_schema

PROMPT = """You are an expert data analyst. Write one SQLite query that answers the question.

Database schema:
{schema}

{values}{hint}Question: {question}

Rules:
- Return exactly the information asked, in the order asked, and nothing else (no extra columns).
- Use only the tables and columns of the schema. Wrap names containing spaces, dashes or parentheses \
in backticks.
- Text values must match the database exactly (spelling and case): use the example values and the matched \
values above.
- When dividing integers (ratios, percentages, averages of counts), multiply by 1.0 first.
{extra_rules}- Think briefly about the tables, joins and filters needed, then give the final query in a ```sql code block."""

# v2 (essayée sur le dev) : sur un échantillon d'erreurs de dev, plusieurs comptes et sommes étaient gonflés par
# une jointure qui duplique les lignes (« les patients ayant eu un jour… » écrit comme une jointure).
RULES_V2 = """- When a condition depends on another table ("patients who ever had...", "users who have posted"), \
filter with EXISTS or IN on that table instead of joining it, so that rows are not duplicated; if you must \
join, count with COUNT(DISTINCT ...).
- Apply every condition stated in the question and the hint, and no other.
"""
PROMPT_RULES = {"v1": "", "v2": RULES_V2}

VALUES_HEAD = "Values from the database that appear in the question (table.column = value):\n"

FIX_ERROR = """The query failed with this error:
{error}
Write a corrected query in a ```sql code block."""

FIX_EMPTY = """The query ran but returned no rows. Check the filters (exact spelling and case of text values, \
date formats) and the joins. Write a corrected query in a ```sql code block. If the answer is truly empty, \
repeat the query unchanged."""


@dataclass
class Attempt:
    sql: str
    error: str = ""
    n_rows: int = -1
    raw: str = ""


@dataclass
class Answer:
    question: str
    sql: str = ""
    result: db.Result | None = None
    error: str = ""
    attempts: list[Attempt] = field(default_factory=list)
    values: list[tuple] = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.result is not None and not self.error


class Analyst:
    def __init__(self, db_path: str | Path, db_id: str | None = None, llm: LLM | None = None,
                 schema_text: str | None = None, desc_dir: Path | None = None, index: ValueIndex | None = None,
                 use_values: bool = True, max_attempts: int = MAX_ATTEMPTS, prompt_version: str = PROMPT_VERSION):
        self.db_path = Path(db_path)
        self.db_id = db_id or self.db_path.stem
        self.con = db.connect(self.db_path)
        self.schema: Schema = load_schema(self.con, self.db_id, desc_dir)
        # Texte du schéma : celui fourni (ex. schéma officiel annoté de BIRD) ou la représentation « riche ».
        self.schema_text = schema_text or self.schema.rich()
        self.index = index if index is not None else (ValueIndex.build(self.con, self.schema) if use_values else None)
        self.use_values = use_values
        self.max_attempts = max_attempts
        self.extra_rules = PROMPT_RULES[prompt_version]
        self.llm = llm or LLM()

    def prompt(self, question: str, evidence: str = "") -> tuple[str, list[tuple]]:
        values = self.index.find(f"{question} {evidence}") if (self.use_values and self.index) else []
        vblock = (VALUES_HEAD + "\n".join(f"- {t}.{c} = '{v}'" for t, c, v in values) + "\n\n") if values else ""
        hint = f"Hint: {evidence.strip()}\n" if evidence.strip() else ""
        return PROMPT.format(schema=self.schema_text, values=vblock, hint=hint, question=question.strip(),
                             extra_rules=self.extra_rules), values

    def ask(self, question: str, evidence: str = "") -> Answer:
        t0 = time.perf_counter()
        text, values = self.prompt(question, evidence)
        ans = Answer(question, values=values)
        messages = [{"role": "user", "content": text}]
        for _ in range(self.max_attempts):
            c = self.llm.chat(messages)
            ans.llm_calls += 1
            ans.prompt_tokens += c.prompt_tokens
            ans.completion_tokens += c.completion_tokens
            sql = guard.extract_sql(c.text)
            att = Attempt(sql, raw=c.text)
            ans.attempts.append(att)
            messages.append({"role": "assistant", "content": c.text})
            try:
                guard.check(sql, self.schema.table_names)
                res = db.execute(self.con, sql)
            except (guard.GuardError, db.QueryError) as e:
                att.error = str(e)
                messages.append({"role": "user", "content": FIX_ERROR.format(error=att.error)})
                continue
            att.n_rows = len(res.rows)
            ans.sql, ans.result, ans.error = sql, res, ""
            if res.rows:
                break
            if len(ans.attempts) >= 2 and ans.attempts[-2].sql == sql:
                break                                     # le modèle confirme un résultat vide
            messages.append({"role": "user", "content": FIX_EMPTY})
        if ans.result is None:
            ans.sql = ans.attempts[-1].sql if ans.attempts else ""
            ans.error = ans.attempts[-1].error if ans.attempts else "no attempt"
        ans.latency_s = time.perf_counter() - t0
        return ans
