"""Serveur MCP Open-Meteo : 4 outils, 1 ressource, 1 prompt.

  meteo-mcp                         # transport stdio (Claude Desktop, Claude Code, agents locaux…)
  meteo-mcp --http --port 8000      # transport Streamable HTTP, point d'entrée /mcp

Les outils sont en lecture seule et idempotents (annotations MCP), valident leurs arguments et
renvoient des erreurs explicites en français (ToolError) que le client — ou le modèle — peut corriger.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .openmeteo import MAX_FORECAST_DAYS, MAX_HISTORY_DAYS, OpenMeteo, OpenMeteoError
from .wmo import WMO_CODES

INSTRUCTIONS = """Données météo mondiales issues d'Open-Meteo (gratuit, sans clé).
- chercher_lieu : trouver les coordonnées d'une ville (à utiliser en cas d'homonymes) ;
- previsions : prévisions quotidiennes jusqu'à 16 jours ;
- historique : météo observée jour par jour sur une période passée, avec un résumé calculé
  (record de chaleur, cumul de pluie, jours de pluie…) : utilisez le résumé plutôt que de recalculer ;
- qualite_air : indice européen de qualité de l'air et polluants, maintenant.
Les dates sont au format AAAA-MM-JJ ; températures en °C, pluie en mm, vent en km/h."""

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=True)

Lieu = Annotated[str | None, Field(description="nom du lieu (ex. « Lyon ») ; ignoré si latitude et longitude sont données")]
Lat = Annotated[float | None, Field(description="latitude en degrés décimaux (facultatif)", ge=-90, le=90)]
Lon = Annotated[float | None, Field(description="longitude en degrés décimaux (facultatif)", ge=-180, le=180)]
Pays = Annotated[str | None, Field(description="code pays ISO à 2 lettres pour lever une ambiguïté (ex. FR). Les "
                                   "territoires d'outre-mer ont leur propre code : RE La Réunion, GP Guadeloupe, "
                                   "MQ Martinique, GF Guyane, YT Mayotte, PM Saint-Pierre-et-Miquelon")]


def create_server(om: OpenMeteo | None = None) -> MCPServer:
    om = om or OpenMeteo(cache_dir=Path(os.environ["METEO_CACHE_DIR"]) if os.environ.get("METEO_CACHE_DIR") else None)
    mcp = MCPServer("meteo-open-meteo", title="Météo (Open-Meteo)", instructions=INSTRUCTIONS, version="1.0.0",
                    log_level=os.environ.get("METEO_LOG_LEVEL", "WARNING"))

    def guard(fn, *args):
        try:
            return fn(*args)
        except OpenMeteoError as e:
            raise ToolError(str(e)) from None

    def place_info(p: dict) -> dict:
        info = {k: p.get(k) for k in ("nom", "region", "pays", "latitude", "longitude") if p.get(k) is not None}
        if p.get("homonymes"):
            info["attention"] = ("lieu choisi = premier résultat du géocodage ; homonymes : " + " ; ".join(p["homonymes"])
                                 + ". Précisez le paramètre pays (ex. FR) ou les coordonnées si ce n'est pas le bon.")
        return info

    DAY_FORMAT = "date : temps ; max/min °C ; pluie mm (probabilité de pluie %) ; vent max km/h"

    def day_line(r: dict) -> str:
        """Une ligne par jour : 31 jours tiennent en ~2 000 caractères au lieu de ~6 000 en JSON indenté."""
        def v(key):
            return "?" if r.get(key) is None else r[key]
        rain = f"{v('precip_mm')} mm" + (f" ({r['proba_pluie_pct']} %)" if r.get("proba_pluie_pct") is not None else "")
        return f"{r['date']} : {r.get('temps') or '?'} ; {v('temp_max_c')}/{v('temp_min_c')} °C ; {rain} ; vent {v('vent_max_kmh')} km/h"

    @mcp.tool(description="Service de géocodage : cherche un lieu par son nom et renvoie les candidats (nom, région, "
              "département, pays, coordonnées, altitude, population). Pour connaître la région, l'altitude ou la "
              "population d'une commune, ou choisir parmi des homonymes.", annotations=READ_ONLY)
    def chercher_lieu(nom: Annotated[str, Field(description="nom du lieu, ex. « Saint-Étienne »")],
                      pays: Pays = None,
                      nombre: Annotated[int, Field(description="nombre de résultats", ge=1, le=10)] = 5) -> dict:
        hits = guard(om.geocode, nom, nombre, pays)
        return {"requete": nom, "resultats": hits, "nombre": len(hits)}

    @mcp.tool(description=f"Prévisions météo quotidiennes (1 à {MAX_FORECAST_DAYS} jours) pour un lieu : "
              "temps, températures min/max, pluie, probabilité de pluie, vent.", annotations=READ_ONLY)
    def previsions(lieu: Lieu = None, latitude: Lat = None, longitude: Lon = None, pays: Pays = None,
                   jours: Annotated[int, Field(description="nombre de jours", ge=1, le=MAX_FORECAST_DAYS)] = 7) -> dict:
        p = guard(om.resolve, lieu, latitude, longitude, pays)
        f = guard(om.forecast, p["latitude"], p["longitude"], jours)
        return {"lieu": place_info(p), "fuseau": f["fuseau"], "format_jours": DAY_FORMAT,
                "jours": [day_line(r) for r in f["jours"]]}

    @mcp.tool(description=f"Météo passée jour par jour entre deux dates (au plus {MAX_HISTORY_DAYS} jours, jusqu'à "
              "hier) et un résumé calculé : records de température et leurs dates, moyennes, cumul de pluie, "
              "nombre de jours de pluie (≥ 1 mm).", annotations=READ_ONLY)
    def historique(date_debut: Annotated[str, Field(description="première date, AAAA-MM-JJ")],
                   date_fin: Annotated[str, Field(description="dernière date incluse, AAAA-MM-JJ")],
                   lieu: Lieu = None, latitude: Lat = None, longitude: Lon = None, pays: Pays = None,
                   inclure_jours: Annotated[bool, Field(description="détailler chaque jour (sinon le résumé seul)")] = True) -> dict:
        guard(om.check_period, date_debut, date_fin)
        p = guard(om.resolve, lieu, latitude, longitude, pays)
        h = guard(om.history, p["latitude"], p["longitude"], date_debut, date_fin)
        # Le résumé AVANT le détail : si le client tronque une longue sortie, c'est le détail qui saute.
        out = {"lieu": place_info(p), "periode": f"{date_debut} → {date_fin}", "source": h["source"],
               "fuseau": h["fuseau"], "resume": h["resume"]}
        if inclure_jours:
            out["format_jours"] = DAY_FORMAT
            out["jours"] = [day_line(r) for r in h["jours"]]
        return out

    @mcp.tool(description="Qualité de l'air actuelle : indice européen (0-100+, plus bas = meilleur), PM10, PM2.5, "
              "dioxyde d'azote, ozone.", annotations=READ_ONLY)
    def qualite_air(lieu: Lieu = None, latitude: Lat = None, longitude: Lon = None, pays: Pays = None) -> dict:
        p = guard(om.resolve, lieu, latitude, longitude, pays)
        return {"lieu": place_info(p), **guard(om.air_quality, p["latitude"], p["longitude"])}

    @mcp.resource("meteo://codes-wmo", name="codes-wmo", mime_type="text/plain",
                  description="Signification des codes météo WMO utilisés par Open-Meteo")
    def codes_wmo() -> str:
        return "\n".join(f"{k} : {v}" for k, v in WMO_CODES.items())

    @mcp.prompt(description="Rédiger un bulletin météo court et concret pour un lieu")
    def bulletin(lieu: str, jours: int = 3) -> str:
        return (f"Rédige un bulletin météo pour {lieu} sur les {jours} prochains jours. Appelle l'outil previsions "
                f"(lieu={lieu!r}, jours={jours}), puis résume en 4 phrases au plus : temps, températures, pluie, "
                "vent, et un conseil pratique. N'invente aucune valeur absente des données.")

    return mcp


def main(argv=None):
    ap = argparse.ArgumentParser(description="Serveur MCP Open-Meteo")
    ap.add_argument("--http", action="store_true", help="transport Streamable HTTP au lieu de stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    logging.getLogger("httpx").setLevel(logging.WARNING)   # pas une ligne de log par requête HTTP
    server = create_server()
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
