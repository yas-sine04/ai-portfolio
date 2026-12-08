"""Outils Wikipédia (API MediaWiki publique, sans clé) : recherche d'articles et lecture d'un article.

Toutes les réponses de l'API sont mises en cache sur disque (une requête = un fichier JSON). Le benchmark
est ainsi rejouable à l'identique, alors que Wikipédia change tous les jours ; le numéro de révision de
chaque article lu est conservé.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import time
import unicodedata
from pathlib import Path

import httpx

from ..config import WIKI_CACHE
from .base import Tool, ToolError

MIN_INTERVAL_S = 1.0   # politesse envers l'API publique (et évite les 429)
USER_AGENT = "ai-portfolio-tool-agent/1.0 (educational project; python-httpx)"  # ASCII obligatoire


class WikipediaClient:
    def __init__(self, lang: str = "fr", cache_dir: Path | None = WIKI_CACHE, offline: bool = False,
                 http: httpx.Client | None = None):
        self.api = f"https://{lang}.wikipedia.org/w/api.php"
        self.cache_dir, self.offline = cache_dir, offline
        self.http = http or httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT})
        self._last = 0.0

    def _get(self, params: dict) -> dict:
        params = {**params, "format": "json", "formatversion": 2}
        key = hashlib.sha1(json.dumps(params, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            return json.loads(path.read_text())["response"]
        if self.offline:
            raise ToolError("Wikipédia indisponible (mode hors ligne, requête absente du cache)")
        data = self._fetch(params)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"params": params, "response": data}, ensure_ascii=False))
        return data

    def _fetch(self, params: dict, retries: int = 4) -> dict:
        """Requêtes espacées d'au moins MIN_INTERVAL_S ; sur 429/5xx, nouvelle tentative (Retry-After)."""
        for attempt in range(retries + 1):
            wait = self._last + MIN_INTERVAL_S - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.http.get(self.api, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == retries:
                    raise ToolError(f"Wikipédia indisponible (HTTP {r.status_code}), réessayez plus tard")
                retry_after = r.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()

    def search(self, query: str, limit: int = 5) -> list[dict]:
        d = self._get({"action": "query", "list": "search", "srsearch": query, "srlimit": limit})
        return [{"title": h["title"], "snippet": html.unescape(re.sub(r"<[^>]+>", "", h.get("snippet", "")))}
                for h in d.get("query", {}).get("search", [])]

    def page(self, title: str) -> dict:
        d = self._get({"action": "query", "prop": "extracts|revisions", "explaintext": 1, "redirects": 1,
                       "rvprop": "ids", "titles": title})
        pages = d.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            raise ToolError(f"aucun article intitulé « {title} » : utilisez d'abord wikipedia_recherche")
        p = pages[0]
        return {"title": p["title"], "revid": (p.get("revisions") or [{}])[0].get("revid"),
                "text": p.get("extract", "")}


def paragraphs_matching(text: str, query: str, k: int = 4) -> list[str]:
    """Paragraphes contenant le plus de mots de la requête (mots de 3 lettres ou plus, sans accents)."""
    def norm(s):
        return re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFD", s.lower()))
    # Racines de 6 lettres : « inauguration » retrouve « inauguré ». Plus court, le bruit augmente.
    stems = {w[:6] for w in re.findall(r"\w+", norm(query)) if len(w) >= 3}
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 40]
    scored = [(sum(st in norm(p) for st in stems), i, p) for i, p in enumerate(paras)]
    best = sorted([s for s in scored if s[0] > 0], key=lambda s: (-s[0], s[1]))[:k]
    return [p for _, _, p in sorted(best, key=lambda s: s[1])]


def make_wikipedia_tools(client: WikipediaClient) -> list[Tool]:
    def recherche(requete: str) -> str:
        hits = client.search(requete)
        if not hits:
            return "Aucun résultat. Reformulez avec d'autres mots-clés."
        return "\n".join(f"- {h['title']} : {h['snippet']}" for h in hits)

    def lire(titre: str, recherche: str | None = None) -> str:
        p = client.page(titre)
        head = f"Article « {p['title']} » (révision {p['revid']})\n"
        if recherche:
            found = paragraphs_matching(p["text"], recherche)
            if found:
                return head + "Passages contenant les mots recherchés :\n\n" + "\n\n".join(found)
            head += "(aucun passage ne contient les mots recherchés ; voici le début de l'article)\n"
        return head + p["text"][:2500]

    return [
        Tool("wikipedia_recherche",
             "Cherche des articles dans Wikipédia en français. Renvoie les titres et un court extrait. "
             "Étape 1 pour toute question factuelle (dates, personnes, lieux, entreprises).",
             {"type": "object", "properties": {"requete": {"type": "string", "description": "mots-clés"}},
              "required": ["requete"]}, recherche),
        Tool("wikipedia_lire",
             "Lit un article de Wikipédia en français (titre exact, tel que renvoyé par wikipedia_recherche). "
             "Sans « recherche », renvoie le début de l'article ; avec « recherche » (mots-clés), renvoie les "
             "passages de l'article qui les contiennent.",
             {"type": "object", "properties": {
                 "titre": {"type": "string", "description": "titre exact de l'article"},
                 "recherche": {"type": "string", "description": "mots-clés à chercher dans l'article (facultatif)"}},
              "required": ["titre"]}, lire),
    ]
