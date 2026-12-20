# 06 · Projet phare : API de scoring de churn en production

> Le modèle du [projet 01](../01-churn-prediction) et les explications du [projet 04](../04-churn-explainability),
> servis par une **API REST conteneurisée** : validation stricte des entrées, décision métier,
> raisons en langage clair, métriques Prometheus, logs structurés, tests de non-régression et de charge.

**Stack :** FastAPI · Pydantic v2 · LightGBM · SHAP · Docker (multi-étapes) · Prometheus · pytest

![Démo](docs/demo.png)

## Ce que fait l'API

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d @client.json   # client d'exemple fourni
```
```json
{
  "customer_id": "7590-VHVEG",
  "churn_probability": 0.6786,
  "risk_level": "élevé",
  "contact_recommended": true,
  "threshold": 0.36,
  "reasons": [
    {"concept": "ancienneté", "text": "Ancienneté : 1 mois (augmente le risque)", ...},
    {"concept": "engagement (contrat)", "text": "Contrat sans engagement : oui (augmente le risque)", ...},
    {"concept": "services de protection", "text": "Sécurité en ligne : non (augmente le risque)", ...}
  ],
  "model_version": "9c059e76145d"
}
```

| Endpoint | Rôle |
|---|---|
| `POST /predict` | Score d'un client, recommandation et 3 raisons (`?explain=false` pour aller plus vite) |
| `POST /predict/batch` | Jusqu'à 1 000 clients par appel (campagnes marketing) |
| `GET /model/info` | Modèle, version (hash), seuil, métriques de test |
| `GET /health` | Sonde de vie (utilisée par le `HEALTHCHECK` Docker) |
| `GET /metrics` | Métriques Prometheus : requêtes, latence, **distribution des scores** (dérive) |
| `GET /` · `/docs` | Page de démo · documentation OpenAPI interactive |

## Architecture

```mermaid
flowchart LR
    C[CRM ou campagne<br/>marketing] -->|POST /predict<br/>POST /predict/batch| V
    subgraph api [Conteneur API · FastAPI, image slim non-root]
        V[Validation Pydantic<br/>catégories, bornes,<br/>cohérence métier] --> F[Features<br/>même code que<br/>l'entraînement]
        F --> M[LightGBM calibré<br/>modèle versionné<br/>par hash]
        M --> D[Décision<br/>niveau de risque,<br/>contact si p ≥ 0,36]
        M --> E[3 raisons<br/>SHAP regroupé<br/>par concept]
        D --> J[(Journal JSONL<br/>des prédictions)]
        V -.-> X[/GET /metrics : requêtes,<br/>latence, scores/]
    end
```

Le code des features vient du package du [projet 01](../01-churn-prediction) et les explications de celui du
[projet 04](../04-churn-explainability) : l'API ne réimplémente rien. Le journal des prédictions et
l'histogramme des scores servent au suivi de dérive.

## Choix d'ingénierie

- **Validation stricte.** Les catégories sont contraintes (`Literal`), les bornes vérifiées, les champs
  inconnus refusés, et des **règles de cohérence métier** s'appliquent : pas de « sécurité en ligne »
  sans internet. Un test vérifie que **les 7 043 clients réels** passent la validation, pour s'assurer
  qu'elle n'est pas trop stricte.
- **Zéro écart entraînement / production.** L'API importe le *même* code de features que l'entraînement
  (package `churn`). Un **test de non-régression** compare les probabilités de l'API à celles du
  pipeline offline sur un échantillon de référence.
- **Version du modèle = hash du fichier.** Chaque réponse indique quel modèle l'a produite, ce qui permet
  de la tracer.
- **Observabilité.** Logs JSON avec `request_id` propagé (en-tête `x-request-id`), compteurs et
  histogrammes Prometheus. Un journal des prédictions en JSONL (`PREDICTION_LOG`) sert de base au
  monitoring de dérive.
- **Image Docker multi-étapes.** Les dépendances sont compilées dans l'image complète, puis seul le
  venv et `libgomp` (requis par LightGBM) sont copiés dans une image *slim*. L'image tourne avec un
  utilisateur non-root et un healthcheck. Les versions des bibliothèques sont figées, car un modèle
  joblib doit être rechargé avec les mêmes versions.

## Performance : un problème trouvé et corrigé grâce au test de charge

Le premier test de charge donnait **28 requêtes/s**. Le profilage a montré que `CalibratedClassifierCV`
gardait **5 copies** du pipeline, donc le préprocessing (5 ms) tournait 5 fois par requête. Le passage à
`ensemble=False` (un modèle et un calibrateur) a gardé une qualité identique (ROC-AUC 0,849, Brier 0,134).

| Conteneur, 2 workers, 4 cœurs partagés avec le générateur de charge (2 000 requêtes, 8 clients concurrents) | Débit | p50 | p95 |
|---|---|---|---|
| Avant optimisation (sans explication) | 28 req/s | 253 ms | 473 ms |
| **Après optimisation, sans explication** | **90 req/s** | **80 ms** | **154 ms** |
| Après optimisation, avec explications SHAP | 42 req/s | 101 ms | 399 ms |

Hors charge, une prédiction prend **10 ms** (24 ms avec les explications SHAP).

## Lancer le projet

```bash
make install && make package        # dépendances + copie du modèle entraîné (projet 01)
make test                           # 15 tests
make serve                          # http://localhost:8000
# ou avec Docker, depuis la racine du dépôt :
docker build -f 06-churn-scoring-api/Dockerfile -t churn-api:1.0 .
docker run -p 8000:8000 churn-api:1.0
python scripts/load_test.py -n 2000 -c 8
```

**Déploiement :** `render.yaml` permet un déploiement en un clic sur Render (offre gratuite). L'image
fonctionne telle quelle sur Cloud Run, Azure Container Apps ou un cluster Kubernetes.

## Tests (15)

Santé et infos du modèle · prédiction avec et sans explications · 6 cas d'entrée invalide → 422 ·
imputation de `total_charges` · batch (et limite de 1 000) · **non-régression API = modèle offline** ·
**validation des 7 043 clients réels** · métriques Prometheus et journal des prédictions · page de démo.

## Structure

```
app/
  schemas.py     modèles Pydantic : validation + règles de cohérence métier
  model.py       chargement, versioning, features (code partagé avec l'entraînement), explications
  main.py        endpoints, middleware d'observabilité, métriques Prometheus
  static/        page de démo (HTML/JS sans dépendance)
scripts/
  package_model.py   empaquette modèle + métriques + fond SHAP + échantillon de référence
  load_test.py       test de charge asynchrone (débit, p50/p95/p99)
Dockerfile · docker-compose.yml · render.yaml
```
