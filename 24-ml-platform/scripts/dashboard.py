"""Génère le tableau de bord Grafana de la plateforme (deploy/grafana/dashboards/plateforme.json)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).resolve().parents[1] / "deploy" / "grafana" / "dashboards" / "plateforme.json"


def ts(pid, title, targets, x, y, w=8, h=8, unit=None, desc=None, thresholds=None, step=False):
    fc = {"defaults": {"custom": {"lineWidth": 2, "fillOpacity": 0, "spanNulls": True}}, "overrides": []}
    if step:
        fc["defaults"]["custom"]["lineInterpolation"] = "stepAfter"
        fc["defaults"]["decimals"] = 0
    if unit:
        fc["defaults"]["unit"] = unit
    if thresholds:
        fc["defaults"]["thresholds"] = {"mode": "absolute", "steps": [{"color": "green", "value": None},
                                                                      {"color": "red", "value": thresholds}]}
        fc["defaults"]["custom"]["thresholdsStyle"] = {"mode": "dashed"}
    p = {"id": pid, "type": "timeseries", "title": title, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "fieldConfig": fc, "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                                        "tooltip": {"mode": "multi"}},
         "targets": [{"refId": chr(65 + i), "datasource": DS, "expr": e, "legendFormat": lf}
                     for i, (e, lf) in enumerate(targets)]}
    if desc:
        p["description"] = desc
    return p


def stat(pid, title, expr, x, y, w=4, h=4, unit=None, legend=""):
    return {"id": pid, "type": "stat", "title": title, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "fieldConfig": {"defaults": {"unit": unit or "none", "color": {"mode": "fixed", "fixedColor": "text"}},
                            "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "none", "graphMode": "none",
                        "textMode": "value_and_name" if legend else "value"},
            "targets": [{"refId": "A", "datasource": DS, "expr": expr, "legendFormat": legend, "instant": True}]}


panels = [
    stat(1, "Version servie", "taxi_modele_version", 0, 0),
    stat(2, "Exécution du pipeline en cours", "plateforme_execution_en_cours", 4, 0),
    stat(3, "Exécutions du pipeline", "sum by (decision) (plateforme_executions_total)", 8, 0, w=8,
         legend="{{decision}}"),
    stat(4, "Dernière porte : MAE (min)", "plateforme_derniere_porte_mae_minutes", 16, 0, w=8, unit="m",
         legend="{{modele}}"),
    ts(5, "MAE glissante (2 000 derniers retours)", [("taxi_mae_glissante_minutes", "MAE"),
                                                     ("taxi_biais_glissant_minutes", "biais")], 0, 4, w=12, unit="m",
       thresholds=3.817, desc="Seuil d'alerte : 110 % de la MAE de référence (mars 2024), comme au projet 21."),
    ts(6, "Version servie et exécutions du pipeline", [("taxi_modele_version", "version servie"),
                                                       ("plateforme_execution_en_cours", "pipeline en cours")],
       12, 4, w=12, step=True),
    ts(7, "Requêtes par seconde", [('sum(rate(taxi_requetes_total{route="predict"}[1m]))', "/predict"),
                                   ('sum(rate(taxi_requetes_total{route="retour"}[1m]))', "/retour")], 0, 12,
       unit="reqps"),
    ts(8, "Latence p95 de /predict", [("histogram_quantile(0.95, sum by (le) (rate(taxi_latence_secondes_bucket[1m])))",
                                       "p95")], 8, 12, unit="s", thresholds=0.2),
    ts(9, "Événements écrits dans le stockage (par minute)", [("rate(taxi_evenements_ecrits[1m]) * 60", "{{type}}")],
       16, 12),
    ts(10, "PSI glissant des entrées, par rapport à la fenêtre du modèle servi", [("taxi_derive_psi", "{{colonne}}")],
       0, 20, w=12, thresholds=0.25),
    {"id": 11, "type": "table", "title": "Alertes Prometheus", "datasource": DS,
     "gridPos": {"x": 12, "y": 20, "w": 12, "h": 8},
     "targets": [{"refId": "A", "datasource": DS, "expr": "ALERTS", "format": "table", "instant": True}],
     "fieldConfig": {"defaults": {}, "overrides": [
         {"matcher": {"id": "byName", "options": "alertname"},
          "properties": [{"id": "custom.width", "value": 260}, {"id": "displayName", "value": "alerte"}]},
         {"matcher": {"id": "byName", "options": "alertstate"},
          "properties": [{"id": "custom.width", "value": 90}, {"id": "displayName", "value": "état"}]},
         {"matcher": {"id": "byName", "options": "severite"},
          "properties": [{"id": "displayName", "value": "gravité"}]}]},
     "transformations": [{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True,
                                                                          "__name__": True, "job": True,
                                                                          "instance": True}}}]},
]
board = {"uid": "plateforme", "title": "Plateforme ML : durée de course", "schemaVersion": 41, "version": 1,
         "editable": False, "refresh": "10s", "time": {"from": "now-45m", "to": "now"}, "timezone": "utc",
         "tags": ["plateforme"], "panels": panels}
OUT.write_text(json.dumps(board, ensure_ascii=False, indent=1) + "\n")
print(OUT)
