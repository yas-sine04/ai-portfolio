"""API HTTP et interface web.

uvicorn analyst.api:app --port 8000      →  http://127.0.0.1:8000
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import PROJECT_DIR
from .service import Catalog

API_KEY = os.getenv("ANALYST_API_KEY", "")    # vide : pas d'authentification (usage local)
WEB_DIR = Path(os.getenv("ANALYST_WEB_DIR", PROJECT_DIR / "web"))

app = FastAPI(title="Agent analyste de données", version="0.1.0")
catalog = Catalog()


def check_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "clé d'API absente ou invalide (en-tête X-API-Key)")


class AskIn(BaseModel):
    database: str
    question: str = Field(min_length=3, max_length=1000)
    evidence: str = Field(default="", max_length=2000)
    explain: bool = True


@app.get("/api/health")
def health() -> dict:
    try:
        r = catalog.llm.http.get(catalog.llm.base_url.removesuffix("/v1") + "/health", timeout=3)
        llm = "ok" if r.status_code == 200 else f"http {r.status_code}"
    except Exception as e:
        llm = f"injoignable ({type(e).__name__})"
    return {"status": "ok", "llm": llm, "databases": len(catalog.databases())}


@app.get("/api/databases", dependencies=[Depends(check_key)])
def databases() -> list[dict]:
    return [{"id": k, "importee": k.startswith("import_")} for k in catalog.databases()]


@app.get("/api/databases/{db_id}/schema", dependencies=[Depends(check_key)])
def schema(db_id: str) -> dict:
    try:
        a = catalog.agent(db_id)
    except KeyError:
        raise HTTPException(404, f"base inconnue : {db_id}")
    return {"id": db_id, "tables": [{"name": t.name, "rows": t.n_rows, "columns": [c.name for c in t.columns]}
                                    for t in a.schema.tables]}


@app.post("/api/ask", dependencies=[Depends(check_key)])
def ask(body: AskIn) -> dict:
    try:
        return catalog.ask(body.database, body.question, body.evidence, body.explain)
    except KeyError:
        raise HTTPException(404, f"base inconnue : {body.database}")


@app.post("/api/upload", dependencies=[Depends(check_key)])
async def upload(file: UploadFile = File(...)) -> dict:
    try:
        return {"database": catalog.upload_csv(file.filename or "import.csv", await file.read())}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
