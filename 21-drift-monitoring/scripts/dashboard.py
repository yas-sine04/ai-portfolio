"""Génère les deux tableaux de bord Grafana (monitoring/grafana/dashboards/).

- suivi-duree-course.json : le service en direct (30 dernières minutes), page d'accueil de Grafana ;
- historique-rejeu.json : l'historique hebdomadaire du rejeu (mars 2024 → décembre 2025), importé dans
  Prometheus par `make backfill`, sur une plage de dates absolue.
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "dashboards"


def ts(pid, title, targets, x, y, w=8, h=8, unit=None, extra=None, desc=None, thresholds=None):
    fc = {"defaults": {"custom": {"lineWidth": 2, "fillOpacity": 0, "spanNulls": True}}, "overrides": []}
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
    p.update(extra or {})
    return p


def link(title, uid):
    return {"title": title, "type": "link", "url": f"/d/{uid}", "icon": "dashboard", "targetBlank": False}


live = [
    ts(2, "Requêtes par seconde", [('sum(rate(taxi_requetes_total{route="predict"}[1m]))', "/predict"),
                                   ('sum(rate(taxi_requetes_total{route="retour"}[1m]))', "/retour")], 0, 0,
       unit="reqps"),
    ts(3, "Latence p95 de /predict", [("histogram_quantile(0.95, sum by (le) (rate(taxi_latence_secondes_bucket[1m])))",
                                       "p95")], 8, 0, unit="s", thresholds=0.2),
    ts(4, "MAE glissante (2 000 derniers retours)", [("taxi_mae_glissante_minutes", "MAE"),
                                                     ("taxi_biais_glissant_minutes", "biais")], 16, 0, unit="m",
       thresholds=3.817, desc="Seuil d'alerte : 110 % de la MAE de référence (mars 2024)."),
    ts(5, "PSI glissant des entrées (5 000 dernières requêtes)", [("taxi_derive_psi", "{{colonne}}")], 0, 8,
       thresholds=0.25),
    ts(6, "Durées prédites (quantiles)", [
        ("histogram_quantile(0.5, sum by (le) (rate(taxi_prediction_minutes_bucket[1m])))", "médiane"),
        ("histogram_quantile(0.9, sum by (le) (rate(taxi_prediction_minutes_bucket[1m])))", "90e centile")], 8, 8,
       unit="m"),
    {"id": 7, "type": "table", "title": "Alertes Prometheus actives", "datasource": DS,
     "gridPos": {"x": 16, "y": 8, "w": 8, "h": 8},
     "targets": [{"refId": "A", "datasource": DS, "expr": 'ALERTS{alertstate="firing"}', "format": "table",
                  "instant": True}],
     "fieldConfig": {"defaults": {}, "overrides": [
         {"matcher": {"id": "byName", "options": "alertname"},
          "properties": [{"id": "custom.width", "value": 250}, {"id": "displayName", "value": "alerte"}]},
         {"matcher": {"id": "byName", "options": "alertstate"},
          "properties": [{"id": "custom.width", "value": 90}, {"id": "displayName", "value": "état"}]},
         {"matcher": {"id": "byName", "options": "severite"},
          "properties": [{"id": "displayName", "value": "gravité"}]}]},
     "transformations": [{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True,
                                                                          "__name__": True, "job": True,
                                                                          "instance": True}}}]},
]
history = [
    ts(9, "MAE hebdomadaire et seuil d'alerte", [("last_over_time(taxi_hebdo_mae_minutes[8d])", "MAE {{phase}}"),
                                                 ("last_over_time(taxi_hebdo_seuil_mae_minutes[8d])", "seuil")],
       0, 0, w=12, unit="m"),
    ts(10, "Dérive mesurée par Evidently", [
        ("last_over_time(taxi_hebdo_part_colonnes_derive[8d])", "part des colonnes en dérive"),
        ("last_over_time(taxi_hebdo_derive_prediction[8d])", "dérive des prédictions")], 12, 0, w=12, thresholds=0.1,
       desc="Seuils : 0,5 pour la part des colonnes en dérive, 0,1 pour la dérive des prédictions (ligne pointillée)."),
    ts(11, "Score de dérive par colonne (seuil 0,1)", [("last_over_time(taxi_hebdo_score_derive[8d])", "{{colonne}}")],
       0, 8, w=12, thresholds=0.1),
    ts(12, "Biais hebdomadaire : toutes les courses et courses internes au péage", [
        ("last_over_time(taxi_hebdo_biais_minutes[8d])", "{{perimetre}}")], 12, 8, w=12, unit="m"),
    ts(13, "MAE hebdomadaire par politique de réentraînement", [
        ("last_over_time(taxi_hebdo_mae_politique_minutes[8d])", "{{politique}}")], 0, 16, w=24, unit="m"),
]
dashboards = {
    "suivi-duree-course": {"title": "Durée de course : service en direct", "refresh": "10s",
                           "time": {"from": "now-30m", "to": "now"}, "panels": live,
                           "links": [link("Historique du rejeu (2024-2025)", "historique-rejeu")]},
    "historique-rejeu": {"title": "Durée de course : historique du rejeu hebdomadaire", "refresh": "",
                         "time": {"from": "2024-03-01T00:00:00.000Z", "to": "2026-01-01T00:00:00.000Z"},
                         "panels": history, "links": [link("Service en direct", "suivi-duree-course")]},
}
OUT.mkdir(parents=True, exist_ok=True)
for uid, d in dashboards.items():
    board = {"uid": uid, "timezone": "browser", "schemaVersion": 41, "version": 1, "tags": ["mlops", "taxi"], **d}
    (OUT / f"{uid}.json").write_text(json.dumps(board, indent=1, ensure_ascii=False))
    print(OUT / f"{uid}.json")
