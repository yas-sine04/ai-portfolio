"""Couche applicative : catalogue des bases, import de CSV, question → réponse complète, journal d'audit."""
from __future__ import annotations

import io
import json
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import chart
from .agent import Analyst
from .config import DATA_DIR, DB_DIR, UPLOAD_DIR
from .llm import LLM

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
ROWS_RETURNED = 200
AUDIT_LOG = DATA_DIR / "audit.jsonl"

EXPLAIN_PROMPT = """Question posée sur une base de données : {question}
Requête SQL exécutée : {sql}
Résultat ({n} ligne(s){trunc}), colonnes {columns} :
{rows}

Réponds à la question en français, en une ou deux phrases, uniquement à partir de ce résultat. \
Donne les nombres tels quels (arrondis à 2 décimales au plus). Si le résultat ne permet pas de répondre, dis-le."""


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", Path(name).stem).strip("_").lower()
    return (s or "table")[:40]


class Catalog:
    def __init__(self, db_dir: Path = DB_DIR, upload_dir: Path = UPLOAD_DIR, llm: LLM | None = None,
                 extra: dict[str, Path] | None = None):
        """extra : bases supplémentaires {identifiant: chemin} hors des dossiers du catalogue."""
        self.db_dir, self.upload_dir = Path(db_dir), Path(upload_dir)
        self.extra = dict(extra or {})
        self.llm = llm or LLM()
        self._agents: dict[str, Analyst] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ bases
    def databases(self) -> dict[str, Path]:
        out = {}
        if self.db_dir.exists():
            for p in sorted(self.db_dir.glob("*/*.sqlite")):
                out[p.stem] = p
        if self.upload_dir.exists():
            for p in sorted(self.upload_dir.glob("*.sqlite")):
                out[f"import_{p.stem}"] = p
        out.update(self.extra)
        return out

    def agent(self, db_id: str) -> Analyst:
        with self._lock:
            if db_id not in self._agents:
                dbs = self.databases()
                if db_id not in dbs:
                    raise KeyError(db_id)
                desc = dbs[db_id].parent / "database_description"
                self._agents[db_id] = Analyst(dbs[db_id], db_id, self.llm, desc_dir=desc if desc.exists() else None)
            return self._agents[db_id]

    def upload_csv(self, filename: str, content: bytes) -> str:
        """CSV → base SQLite d'une table (séparateur détecté). Renvoie l'identifiant de la base."""
        import pandas as pd

        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(f"fichier trop volumineux (> {MAX_UPLOAD_BYTES // 2**20} Mo)")
        try:
            df = pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding_errors="replace")
        except Exception as e:
            raise ValueError(f"CSV illisible : {e}") from e
        if df.empty or len(df.columns) == 0:
            raise ValueError("CSV vide")
        df.columns = [str(c).strip() or f"col_{i}" for i, c in enumerate(df.columns)]
        name = safe_name(filename)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        path = self.upload_dir / f"{name}.sqlite"
        path.unlink(missing_ok=True)
        with sqlite3.connect(path) as con:
            df.to_sql(name, con, index=False)
        with self._lock:
            self._agents.pop(f"import_{name}", None)
        return f"import_{name}"

    # ------------------------------------------------------------------ questions
    def explain(self, question: str, sql: str, columns: list[str], rows: list[tuple], truncated: bool) -> str:
        shown = "\n".join(" | ".join(str(v) for v in r) for r in rows[:20])
        prompt = EXPLAIN_PROMPT.format(question=question, sql=sql, n=len(rows), columns=columns, rows=shown,
                                       trunc=", tronqué" if truncated or len(rows) > 20 else "")
        return self.llm.chat([{"role": "user", "content": prompt}], max_tokens=200).text.strip()

    def ask(self, db_id: str, question: str, evidence: str = "", explain: bool = True) -> dict:
        t0 = time.perf_counter()
        a = self.agent(db_id)
        ans = a.ask(question, evidence)
        out = {"database": db_id, "question": question, "sql": ans.sql, "ok": ans.ok, "error": ans.error,
               "attempts": [{"sql": t.sql, "error": t.error, "n_rows": t.n_rows} for t in ans.attempts],
               "values": [list(v) for v in ans.values], "llm_calls": ans.llm_calls,
               "columns": [], "rows": [], "n_rows": 0, "truncated": False, "chart": None, "chart_png": None,
               "answer": ""}
        if ans.ok:
            res = ans.result
            spec = chart.choose(res.columns, res.rows)
            out.update({"columns": res.columns, "rows": [list(r) for r in res.rows[:ROWS_RETURNED]],
                        "n_rows": len(res.rows), "truncated": res.truncated or len(res.rows) > ROWS_RETURNED,
                        "chart": spec.kind, "chart_png": chart.render_png(res.columns, res.rows, spec, question[:80])})
            if explain:
                try:
                    out["answer"] = self.explain(question, ans.sql, res.columns, res.rows, res.truncated)
                    out["llm_calls"] += 1
                except Exception as e:      # la réponse chiffrée reste utile sans la phrase
                    out["answer"] = f"(explication indisponible : {e})"
        out["latency_s"] = round(time.perf_counter() - t0, 2)
        self.audit(out)
        return out

    @staticmethod
    def audit(out: dict) -> None:
        """Journal d'audit (une ligne JSON par question) : qui a demandé quoi, quelle requête a tourné."""
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **{k: out[k] for k in (
            "database", "question", "sql", "ok", "error", "n_rows", "llm_calls", "latency_s")},
            "attempts": len(out["attempts"])}
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
