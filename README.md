# Portfolio IA / Data Science

Projets de machine learning **de bout en bout** sur des données réelles : de la donnée brute à l'API en
production. Chaque projet est testé, reproductible et documenté avec des résultats chiffrés.

## Projets

| # | Projet | Points forts | Résultat clé |
|---|---|---|---|
| 01 | [Prédiction du churn](01-churn-prediction) | 4 modèles tunés en CV, calibration, **seuil optimisé pour le profit** | ROC-AUC 0,849 · +39 400 $ de profit de campagne |
| 02 | [Détection de fraude](02-fraud-detection) | 0,17 % de fraudes, **split temporel**, 8 stratégies de rééquilibrage, seuil par coût | PR-AUC 0,80 · −59 % de coût de fraude |
| 03 | [Prévision des ventes Walmart](03-sales-forecasting) | DuckDB sur 46 M de lignes, **LightGBM global**, backtesting glissant, intervalles | WAPE 9,8 % (−15 % vs meilleure baseline) |
| 04 | [Explicabilité du churn](04-churn-explainability) | SHAP regroupé par concept métier, raisons en langage clair, **analyse d'erreurs et équité** | Angle mort détecté : contrats longs |
| 05 | [Entrepôt de données retail](05-data-pipeline) | **dbt + DuckDB**, contrats de données, table incrémentale, 47 tests de qualité | 47 M lignes en 40 s, 0 test en échec |
| 06 | ⭐ [API de scoring de churn](06-churn-scoring-api) | **FastAPI + Docker**, validation stricte, Prometheus, tests de non-régression et de charge | 90 req/s · 10 ms par prédiction |
| 07 | [Chatbot RAG droit du travail](07-rag-chatbot) | 260 fiches officielles, **E5 + Qdrant + LLM local** (llama.cpp), citations, refus, streaming | 8/12 réponses correctes vs 0/12 sans RAG · 3/3 refus hors sujet |
| 08 | [RAG avancé](08-advanced-rag) | 3 découpages × 5 récupérateurs, **hybride BM25 + vecteurs (RRF)**, reranking, protocole dev/test | hit@5 0,87 vs 0,73 (+14,5 pts, p = 0,03) |
| 09 | [Évaluation d'un RAG](09-rag-evaluation) | **LLM juge validé** contre 40 annotations (kappa de Cohen), fidélité par affirmation, précision et rappel du contexte, comparaison appariée | Précision du contexte +0,20 (p = 0,003) · biais du juge mesurés (κ de 0,26 à 0,51) |
| 10 | [Extraction structurée de reçus](10-structured-extraction) | SROIE, **schéma Pydantic**, nouvelles tentatives guidées par l'erreur, **décodage contraint par grammaire**, découpage par magasin | 63 % de reçus entièrement justes vs 44 % pour les règles (+19 pts, p = 0,001) |
| 11 | [Fine-tuning LoRA sur CPU](11-llm-finetuning) | Qwen2.5-0.5B, **LoRA** (1,75 % des poids), perte masquée sur le prompt, boucle explicite, 69 min sur CPU | 64 % vs 4 % avant fine-tuning, au niveau d'un modèle 8× plus gros |
| 12 | ⭐ [Assistant documentaire en production](12-doc-assistant) | FastAPI + **SSE**, citations cliquables, refus hors périmètre, Prometheus, journal d'usage anonyme, **Docker Compose** (LLM + API), non-régression de bout en bout | Bonne fiche 11/12 · refus 3/3 · sources en 1 s, réponse complète en 25 à 40 s sur CPU |

**119 tests automatisés** au total, exécutés par la CI GitHub Actions (plus un build et un smoke test
de l'image Docker). Les projets LLM (07 à 12) sont testés avec des LLM et des tokeniseurs factices :
la CI n'a besoin ni de GPU, ni de modèle, ni de clé d'API.

## Compétences démontrées

- **ML** : boosting (LightGBM, XGBoost), validation croisée, tuning, calibration, classes déséquilibrées,
  séries temporelles, explicabilité (SHAP), métriques métier (profit, coût, WAPE).
- **Data engineering** : SQL, DuckDB, dbt (staging → marts, incrémental, tests), contrats de données.
- **LLM / IA générative** : RAG (découpage, recherche hybride, reranking), évaluation par LLM juge
  validé contre des annotations, extraction structurée (Pydantic, grammaires JSON), fine-tuning LoRA,
  LLM local (llama.cpp), streaming SSE.
- **MLOps / production** : FastAPI, Pydantic, Docker multi-étapes, Prometheus, logs structurés, CI,
  tests de non-régression, profilage et optimisation de latence.
- **Rigueur** : aucune fuite de données (splits temporels, seuils choisis hors test), intervalles de
  confiance, limites documentées.

## Reproduire

```bash
python -m venv .venv && source .venv/bin/activate
bash scripts/download_data.sh            # Telco, Credit Card Fraud, M5, fiches travail-emploi (AgentPublic), SROIE
cd 01-churn-prediction && make install train test
```

Chaque projet a son README (démarche, résultats, limites) et un `Makefile`.
