# 12 · ⭐ Assistant documentaire en production : droit du travail

> L'aboutissement de la semaine 2 : un assistant qui répond aux questions de droit du travail à partir
> des **260 fiches officielles**, avec **citations cliquables**, **refus hors périmètre**, réponse en
> **streaming**, API **FastAPI**, **métriques Prometheus**, **journal d'usage**, déploiement
> **docker compose** (LLM local + API) et **test de non-régression** de bout en bout. Chaque choix
> technique vient d'une mesure des projets 07 à 09.

**Stack :** FastAPI · SSE · llama.cpp (Qwen3-4B) · BM25 + E5 + reranker MiniLM · Prometheus ·
SQLite · Docker Compose · pytest

## Résultats

![Interface : réponse en streaming, citations cliquables, extrait de la source déplié](reports/figures/interface.png)

**Test de non-régression de bout en bout** (`make regression`, vrai LLM, configuration de
production). Il rejoue les 15 questions écrites à la main au projet 07 : 12 dans le périmètre,
3 hors périmètre.

| Critère | Résultat | Seuil bloquant |
|---|---|---|
| Bonne fiche parmi les 4 extraits (hit@4) | 11 / 12 | ≥ 90 % |
| Questions du périmètre traitées (non refusées) | 11 / 12 | ≥ 75 % |
| Réponses avec au moins une citation | 11 / 11 | ≥ 90 % |
| Refus des questions hors périmètre | **3 / 3** | 100 % |
| Latence médiane (premier passage) | 36,5 s | (suivie, non bloquante) |

Le seul échec, la période d'essai d'un cadre, vient de la récupération : la bonne fiche n'est pas
dans les extraits et l'assistant **refuse au lieu d'inventer**.

**Latence perçue, mesurée en streaming** sur 3 questions jamais posées (CPU, 4 cœurs) :

| Étape | Temps |
|---|---|
| Sources affichées | 0,9 à 1,5 s |
| Premier mot de la réponse | 12,8 à 15,3 s (lecture du prompt de ~1 300 tokens par le LLM) |
| Réponse complète | 24,3 à 37,2 s |

Une question déjà posée bénéficie du cache de prompt de llama.cpp : premier mot en 1,3 à 1,7 s.

**Déploiement vérifié avec Docker Compose** :
- image de l'API de 2,4 Go, construite en 2 min 38 ;
- API prête en 13 s une fois les modèles en cache (`HF_HUB_OFFLINE=1`) ;
- `POST /api/ask` à travers les deux conteneurs : réponse citée en 35 s ;
- `/metrics` et `/api/usage` alimentés ;
- disque total mesuré : 7,2 Go, détail dans [docs/deploiement.md](docs/deploiement.md).

9 tests rapides, sans LLM ni réseau, couvrent :
- l'API, le flux SSE, l'erreur 503 et la validation ;
- l'absence du texte des questions dans le journal ;
- la non-régression de la récupération sur un mini-corpus.

## Architecture

```mermaid
flowchart LR
    U[Navigateur<br/>interface web] -->|GET /api/ask/stream<br/>SSE| A
    C[Client API] -->|POST /api/ask| A
    subgraph api [Conteneur API · FastAPI]
        A[Validation<br/>Pydantic] --> R[Récupération hybride<br/>BM25 + E5 · RRF]
        R --> K[Reranking<br/>MiniLM, 20 → 4]
        K --> P[Prompt :<br/>extraits numérotés,<br/>citations, refus]
        A --> M[(Journal d'usage<br/>SQLite)]
        A --> X[/GET /metrics<br/>Prometheus/]
    end
    P -->|API OpenAI| L[Conteneur LLM<br/>llama.cpp · Qwen3-4B]
    L -->|tokens en flux| A
```

| Choix | Justification mesurée |
|---|---|
| Découpage à taille fixe + hybride BM25/E5 (RRF) | +10 points de hit@5 par rapport aux vecteurs seuls (projet 08, p = 0,005) |
| Reranker MiniLM plutôt que BGE-M3 | BGE-M3 : +2,7 points non significatifs pour 9 fois plus de latence sur CPU (projet 08) |
| Citations obligatoires et refus explicite | Sans documents, le même LLM se trompe sur 10 questions sur 12 et répond aux 3 questions hors sujet (projet 07) |
| Qwen3-4B plutôt que Qwen2.5-3B | Le 3B inventait des informations absentes des extraits (projet 07) |
| Streaming | Une réponse prend 25 à 40 s sur CPU : les sources s'affichent en ~1 s et le texte commence vers 13 s |

## Fonctionnalités

- **`POST /api/ask`** : réponse complète en JSON (réponse, numéros cités, sources avec titre, URL de
  la fiche officielle et extrait, tokens, latences, coût estimé).
- **`GET /api/ask/stream?q=`** : flux SSE (`sources`, puis `token`..., puis `done`), utilisé par
  l'interface.
- **Interface web** (`/`) : réponse en direct, citations `[n]` cliquables qui mettent en évidence la
  source et déplient l'extrait, lien vers la fiche officielle, exemples de questions.
- **`GET /health`** : état du LLM et de l'index. **`GET /metrics`** : compteurs Prometheus (requêtes
  par issue, histogramme de latence, tokens). **`GET /api/usage`** : synthèse du journal d'usage
  (volume, taux de refus, tokens, latence moyenne et p95, coût estimé si un prix est configuré).
- **Robustesse** : validation des entrées (3 à 500 caractères), LLM indisponible → 503 avec un message
  clair (et événement `error` dans le flux), nouvelles tentatives sur les erreurs réseau et 5xx,
  logs structurés en JSON.
- **Vie privée** : le journal d'usage ne conserve pas le texte des questions, seulement une empreinte.

## Lancer le projet

```bash
# Avec Docker (recommandé) : LLM + API
bash ../scripts/download_data.sh && bash ../scripts/start_llm.sh --download-only
docker compose up --build                 # http://localhost:8000

# Sans Docker
make install
make -C ../07-rag-chatbot llm             # serveur LLM local
make run                                  # http://localhost:8000
make regression                           # test de bout en bout contre le vrai système
make test                                 # tests rapides (LLM factice, mini-corpus)
```

Déploiement sur un serveur, API hébergée, sécurité : voir [docs/deploiement.md](docs/deploiement.md).
Script de la vidéo de démonstration : [docs/demo_video.md](docs/demo_video.md).

## Structure

```
12-doc-assistant/
├── src/docassist/
│   ├── config.py       # configuration par variables d'environnement
│   ├── engine.py       # récupération + génération citée, complète ou en flux
│   ├── api.py          # FastAPI : endpoints, SSE, Prometheus, logs, erreurs
│   ├── usage.py        # journal d'usage SQLite (sans le texte des questions)
│   ├── regression.py   # test de non-régression de bout en bout, avec seuils
│   └── static/index.html
├── tests/              # API, flux, erreurs, vie privée, non-régression de la récupération
├── docs/               # déploiement, script vidéo
├── Dockerfile · docker-compose.yml · requirements.txt
└── reports/            # résultats de la non-régression, captures d'écran
```

## Limites et pistes

- **Latence** : 25 à 40 s par réponse sur CPU, dont ~13 s avant le premier mot. Le streaming rend
  l'attente supportable, mais un usage réel demanderait un GPU ou une API hébergée
  (`LLM_BASE_URL`, voir le guide de déploiement). Le test de non-régression vérifie alors la qualité.
- **Le test de non-régression est petit** (15 questions) et ses questions ont servi à mettre au point
  le prompt au projet 07 : c'est un garde-fou contre les régressions, pas une mesure de qualité.
  L'évaluation chiffrée est celle des projets 08 et 09.
- **Extraits redondants** : plusieurs extraits viennent souvent de la même fiche (3 sur 4 dans la
  capture d'écran). Regrouper les passages par fiche laisserait de la place à d'autres sources.
- **Corpus figé** à la date du téléchargement, et certaines fiches se contredisent entre elles.
  Exemple : congé pour le décès d'un enfant de 2 jours dans la fiche sur les salariés détachés,
  contre 12 jours dans celle sur les congés familiaux. L'assistant cite, mais ne date pas ses sources.
- **Pas d'authentification ni de limite de débit** : à ajouter au niveau du reverse proxy avant
  toute exposition publique (voir [docs/deploiement.md](docs/deploiement.md)).
- **Pistes** :
  - retour utilisateur (pouce haut ou bas) relié au journal d'usage ;
  - mise à jour incrémentale de l'index ;
  - suivi des métriques du projet 09 sur des questions réelles anonymisées ;
  - reranker BGE-M3 sur GPU.
