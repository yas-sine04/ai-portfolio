# 07 · Assistant RH : chatbot RAG sur le droit du travail

> Répondre aux questions des salariés et des RH à partir des **260 fiches officielles du ministère du
> Travail**. Chaque affirmation est **citée** et le modèle **refuse** de répondre quand les documents
> ne couvrent pas la question. Tout tourne en local sur CPU : aucune donnée ne sort de la machine et
> aucune clé d'API n'est requise.

**Stack :** Python · sentence-transformers (E5 multilingue) · Qdrant · llama.cpp (Qwen3-4B, API
compatible OpenAI) · Streamlit · httpx · pytest

## Résultats

Évaluation de bout en bout sur 15 questions écrites à la main : 12 questions de droit du travail, avec
la fiche attendue, et 3 questions hors périmètre (TVA, impôts, géographie). La **baseline** est le
**même LLM interrogé sans documents**.

| | RAG (ce projet) | Même LLM sans documents |
|---|---|---|
| Réponses **correctes** (relecture manuelle) | **8 / 12** (IC 95 % : 39–86 %) | 0 / 12 (IC 95 % : 0–24 %) |
| Réponses partielles | 1 | 2 |
| Réponses **fausses** | **1** | **10** |
| Refus sur une question du périmètre | 2 | 0 |
| **Refus corrects hors périmètre** | **3 / 3** | 0 / 3 |
| Réponses accompagnées de sources citées | 10 / 10 | aucune source |
| Bonne fiche parmi les 4 extraits récupérés (hit@4) | 11 / 12 | |

![RAG vs LLM seul](reports/figures/rag_vs_llm.png)

Sans documents, le modèle de 4 milliards de paramètres **invente avec assurance** : 14 jours de
rétractation au lieu de 15, 3 jours de congé pour mariage au lieu de 4, heures supplémentaires
majorées à 100 % dès la 36e heure, TVA à 20 % sur la restauration. Avec le RAG, les erreurs
deviennent rares et surtout **vérifiables** : chaque phrase renvoie à un extrait cliquable.

> **Qui a relu ?** Les verdicts (`reports/manual_review.json`, `reports/baseline_review.json`) ont été
> établis par Claude (assistant IA) en confrontant chaque réponse aux extraits cités et aux fiches du
> corpus, avec une note justificative par question. Ce n'est pas une annotation humaine : les notes
> permettent de la revalider rapidement. Les intervalles (Wilson) rappellent que 12 questions
> restent un petit échantillon. L'évaluation à grande échelle est faite aux projets 08 et 09.

**Coût et latence** (CPU 4 cœurs, sans GPU) :

| Étape | Médiane |
|---|---|
| Récupération (embedding de la question + recherche Qdrant sur 7 803 extraits) | **25 ms** |
| Réponse complète (prompt ~1 130 tokens, réponse ~97 tokens) | **21 s** (max 43 s) |
| Indexation du corpus complet (une seule fois) | 244 s |

La génération représente plus de 99 % du temps. Dans l'interface, la réponse s'affiche **en
streaming** (~7 tokens/s), ce qui rend l'attente acceptable. Un GPU ou une API hébergée réduirait
fortement cette latence sans changer le code : le client parle le protocole OpenAI.

![Interface](reports/figures/app.png)

## Démarche

```mermaid
flowchart LR
    A[260 fiches<br/>travail-emploi.gouv.fr] --> B[reconstruction<br/>des documents]
    B --> C[découpage récursif<br/>1000 car., recouvrement 150]
    C --> D[E5 multilingue<br/>passage: …]
    D --> E[(Qdrant<br/>7 803 vecteurs)]
    Q[Question] --> F[E5 query: …] --> E
    E -->|top 4| G[Prompt :<br/>extraits numérotés<br/>+ règles de citation]
    G --> H[Qwen3-4B local<br/>llama.cpp]
    H --> I["Réponse citée [n]<br/>ou refus"]
```

1. **Données.** Corpus public `AgentPublic/travail-emploi` (DINUM, Licence Ouverte Etalab 2.0) :
   fiches pratiques du ministère du Travail. Le jeu est fourni pré-découpé, avec des coupures au
   milieu des phrases et des intertitres collés au texte. Je **reconstruis les 260 documents**
   (5,5 M caractères, médiane 12 000 caractères) en réassemblant les morceaux dans l'ordre, puis je
   restaure les retours à la ligne avec une heuristique (`corpus.py`).
2. **Découpage** récursif qui coupe en priorité aux paragraphes, puis aux phrases, puis aux espaces
   (1 000 caractères, recouvrement de 150) : 7 803 extraits, médiane de 881 caractères. Le titre de
   la fiche est ajouté à chaque extrait avant l'embedding, pour qu'un extrait isolé garde son contexte.
3. **Embeddings** `intfloat/multilingual-e5-small` (384 dimensions, bon en français, rapide sur CPU)
   avec les préfixes `query:` et `passage:` qu'exige E5. Les vecteurs sont normalisés et la distance
   est cosinus. Ils sont stockés dans **Qdrant** en mode embarqué (un dossier, aucun serveur à gérer) ;
   on passe à un serveur Qdrant en définissant `QDRANT_URL`.
4. **Génération.** Le prompt système impose de répondre **uniquement** à partir des extraits, de citer
   `[n]` après chaque affirmation, et de produire une phrase de refus exacte si l'information manque.
   Température 0. Les citations sont extraites et validées : les numéros hors plage sont ignorés.
5. **Choix du modèle.** J'ai d'abord essayé Qwen2.5-3B, plus rapide, mais il a inventé une
   « rupture conventionnelle » absente des extraits. Qwen3-4B-Instruct (quantifié en 4 bits,
   2,5 Go) respecte nettement mieux les consignes.
6. **Client LLM robuste** (`llm.py`) : protocole OpenAI (llama.cpp, vLLM, Ollama ou une API
   hébergée), **nouvelles tentatives** sur les erreurs réseau et 5xx (pas sur les 4xx), streaming SSE,
   comptage des tokens et de la latence.
7. **Évaluation honnête.** Une réponse qui commence à répondre puis conclut « Je ne sais pas » est
   comptée comme un **refus**, pas comme une réponse. Ce cas est apparu sur la question CDD.

## À retenir

- **Le RAG transforme un LLM qui hallucine en assistant vérifiable** : 0 réponse correcte sur 12 sans
  documents, 8 sur 12 avec, et les 3 questions hors sujet sont refusées au lieu de recevoir une
  réponse inventée.
- **Les échecs restants sont surtout des échecs de récupération ou de données, pas du LLM.**
  - *Période d'essai* : la fiche existe, mais la recherche dense remonte 4 extraits sur la période
    d'essai… des CDD. Une recherche hybride (mots-clés + vecteurs) et un reranker devraient corriger
    ce cas : c'est l'objet du projet 08.
  - *Durée maximale d'un CDD* : la réponse (18 mois) est dans un **tableau** que l'extraction HTML a
    aplati, donc illisible pour le modèle. La qualité du parsing compte autant que le modèle.
- **La seule réponse fausse est instructive.** Sur le 1er mai, le modèle répond « pas payé double »
  puis « majoré à 100 % », ce qui revient à payé double, en citant une fiche sur les salariés
  détachés. Les citations permettent de repérer l'erreur immédiatement.
- Sur CPU, **le coût est dans la génération** (21 s), pas dans la recherche (25 ms). L'optimisation
  utile est le streaming côté interface et un modèle servi sur GPU en production.

## Lancer le projet

```bash
make install                    # torch CPU + dépendances
make data                       # télécharge le corpus (30 Mo)
make llm                        # serveur llama.cpp + Qwen3-4B (Docker, 2,5 Go une seule fois)
make index                      # ≈ 4 min sur CPU
make ask Q="Combien de jours de congé pour un mariage ?"
make app                        # interface Streamlit sur http://localhost:8501
make demo-eval                  # 15 questions de bout en bout (≈ 5 min)
make baseline                   # même LLM sans documents
make compare                    # figure RAG vs sans RAG
make test                       # 18 tests, sans LLM ni téléchargement de modèle
```

Pour utiliser un autre fournisseur compatible OpenAI, définissez `LLM_BASE_URL`, `LLM_MODEL` et
`LLM_API_KEY`.

## Structure

```
07-rag-chatbot/
├── src/rag/
│   ├── corpus.py          # reconstruction des documents à partir du jeu pré-découpé
│   ├── chunking.py        # découpage récursif avec recouvrement
│   ├── embeddings.py      # E5 multilingue (préfixes query/passage)
│   ├── vectorstore.py     # Qdrant (embarqué, serveur ou mémoire)
│   ├── llm.py             # client OpenAI-compatible (retries, streaming) + FakeLLM pour les tests
│   ├── prompts.py         # prompt système : citations obligatoires, refus
│   ├── pipeline.py        # récupération → prompt → génération → citations
│   ├── index.py · ask.py · app.py
│   ├── demo_eval.py       # évaluation de bout en bout
│   ├── baseline_no_rag.py # baseline : LLM seul
│   └── compare.py         # figure de synthèse
├── data/demo_questions.json
├── reports/               # réponses, relectures, métriques, figures
└── tests/                 # 18 tests (embedder déterministe, LLM factice, Qdrant en mémoire)
```

## Limites et pistes

- **Petit échantillon** : 12 questions du périmètre, d'où des intervalles larges. Le projet 08
  évalue la récupération sur ~120 questions et le projet 09 la qualité des réponses à plus grande
  échelle.
- **Relecture par une IA** et non par un juriste. Les notes par question rendent la vérification
  rapide, mais elle reste à faire par un humain pour un usage réel.
- **Non-déterminisme** : malgré une température de 0, les réponses peuvent varier légèrement d'un
  run à l'autre. Les verdicts portent sur le run archivé dans `reports/`.
- **Tableaux perdus** à l'extraction : récupérer le HTML source et convertir les tableaux en texte
  structuré (Markdown) corrigerait la question CDD.
- **Fraîcheur** : le corpus est un instantané. En production, il faudrait une réindexation
  incrémentale (empreinte par fiche) et afficher la date de chaque fiche citée.
- Pas d'historique de conversation : chaque question est traitée seule. Une reformulation de la
  question avec le contexte du dialogue serait la prochaine étape.
