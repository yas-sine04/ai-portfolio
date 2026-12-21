# Portfolio IA / Data Science

Projets de machine learning **de bout en bout** sur des données réelles : de la donnée brute à l'API en
production. Chaque projet est testé, reproductible et documenté avec des résultats chiffrés.

## Par où commencer

Chaque semaine se termine par un **projet phare** (⭐) qui assemble les briques des jours précédents :

- **[06 · API de scoring de churn](06-churn-scoring-api)** : un modèle tabulaire servi comme en entreprise
  (validation stricte, raisons SHAP, métriques Prometheus, Docker). Le test de charge a révélé un goulot,
  corrigé après profilage : de 28 à 90 requêtes/s.
- **[12 · Assistant documentaire](12-doc-assistant)** : un RAG en production sur les 260 fiches officielles du
  droit du travail, avec citations cliquables, refus hors périmètre et LLM local. Sur son test de
  non-régression (15 questions), la bonne fiche est retrouvée 11 fois sur 12 et les 3 questions hors sujet
  sont refusées.
- **[18 · Agent analyste de données](18-data-analyst-agent)** : d'une question en français à une requête SQL
  validée, exécutée en lecture seule, puis à un graphique. À égalité avec le prompt officiel de BIRD sur le
  test, 3,4 fois plus rapide, requêtes invalides de 21 à 4.
- **[24 · Plateforme ML de bout en bout](24-ml-platform)** : lac de données, MLflow, service, surveillance et
  un contrôleur qui réentraîne et promeut seul. Démonstration en direct : une promotion, un refus, aucune
  erreur sur 115 200 requêtes.

## Projets

### Semaine 1 · Bases ML et données

| # | Projet | Points forts | Résultat clé |
|---|---|---|---|
| 01 | [Prédiction du churn](01-churn-prediction) | 4 modèles tunés en CV, calibration, **seuil optimisé pour le profit** | ROC-AUC 0,849 · +39 400 $ de profit de campagne |
| 02 | [Détection de fraude](02-fraud-detection) | 0,17 % de fraudes, **split temporel**, 8 stratégies de rééquilibrage, seuil par coût | PR-AUC 0,80 · −59 % de coût de fraude |
| 03 | [Prévision des ventes Walmart](03-sales-forecasting) | DuckDB sur 46 M de lignes, **LightGBM global**, backtesting glissant, intervalles | WAPE 9,8 % (−15 % vs meilleure baseline) |
| 04 | [Explicabilité du churn](04-churn-explainability) | SHAP regroupé par concept métier, raisons en langage clair, **analyse d'erreurs et équité** | Angle mort détecté : contrats longs |
| 05 | [Entrepôt de données retail](05-data-pipeline) | **dbt + DuckDB**, contrats de données, table incrémentale, 47 tests de qualité | 47 M lignes en 40 s, 0 test en échec |
| 06 | ⭐ [API de scoring de churn](06-churn-scoring-api) | **FastAPI + Docker**, validation stricte, Prometheus, tests de non-régression et de charge | 90 req/s · 10 ms par prédiction |

### Semaine 2 · LLM et IA générative

| # | Projet | Points forts | Résultat clé |
|---|---|---|---|
| 07 | [Chatbot RAG droit du travail](07-rag-chatbot) | 260 fiches officielles, **E5 + Qdrant + LLM local** (llama.cpp), citations, refus, streaming | 8/12 réponses correctes vs 0/12 sans RAG · 3/3 refus hors sujet |
| 08 | [RAG avancé](08-advanced-rag) | 3 découpages × 5 récupérateurs, **hybride BM25 + vecteurs (RRF)**, reranking, protocole dev/test | hit@5 0,87 vs 0,73 (+14,5 pts, p = 0,03) |
| 09 | [Évaluation d'un RAG](09-rag-evaluation) | **LLM juge validé** contre 40 annotations (kappa de Cohen), fidélité par affirmation, précision et rappel du contexte, comparaison appariée | Précision du contexte +0,20 (p = 0,003) · biais du juge mesurés (κ de 0,26 à 0,51) |
| 10 | [Extraction structurée de reçus](10-structured-extraction) | SROIE, **schéma Pydantic**, nouvelles tentatives guidées par l'erreur, **décodage contraint par grammaire**, découpage par magasin | 63 % de reçus entièrement justes vs 44 % pour les règles (+19 pts, p = 0,001) |
| 11 | [Fine-tuning LoRA sur CPU](11-llm-finetuning) | Qwen2.5-0.5B, **LoRA** (1,75 % des poids), perte masquée sur le prompt, boucle explicite, 69 min sur CPU | 64 % vs 4 % avant fine-tuning, au niveau d'un modèle 8× plus gros |
| 12 | ⭐ [Assistant documentaire en production](12-doc-assistant) | FastAPI + **SSE**, citations cliquables, refus hors périmètre, Prometheus, journal d'usage anonyme, **Docker Compose** (LLM + API), non-régression de bout en bout | Bonne fiche 11/12 · refus 3/3 · sources en 1 s, réponse complète en 25 à 40 s sur CPU |

### Semaine 3 · Agents, vision et audio

| # | Projet | Points forts | Résultat clé |
|---|---|---|---|
| 13 | [Agent à outils](13-tool-agent) | **Function calling** avec une boucle d'agent écrite à la main : calculatrice sûre, SQL en lecture seule, Wikipédia ; 44 questions aux réponses vérifiées | 40/44 (91 %) vs 13/44 pour le même modèle sans outils |
| 14 | [Serveur MCP météo](14-mcp-server) | **Model Context Protocol** (SDK officiel, stdio et HTTP), API Open-Meteo, testé avec un vrai client MCP, Docker | 21/23 (91 %) vs 1/23 sans outils |
| 15 | [Détection d'EPI sur chantier](15-object-detection) | **YOLO11 fine-tuné sur CPU**, AP recalculée par mon code avec IC bootstrap, ablation de l'augmentation, repérage des images en infraction | mAP50 77,2 % · infraction « sans casque » : F1 0,90 |
| 16 | [Segmentation de polypes](16-medical-segmentation) | **U-Net** avec encodeur ResNet18 ImageNet vs appris de zéro, évaluation à la résolution d'origine, contrôle des quasi-doublons | Dice 0,870 vs 0,820 de zéro et 0,401 pour la référence |
| 17 | [Assistant de réunion](17-meeting-assistant) | **Whisper + diarisation** (VAD, empreintes vocales, regroupement) + compte rendu par LLM, chaque étape évaluée sur AMI | WER 27,3 % · DER 15,9 % · ROUGE-1 36,3 vs 27,2 pour l'extractif |
| 18 | ⭐ [Agent analyste de données](18-data-analyst-agent) | Question → **SQL validé (sqlglot) et exécuté en lecture seule**, correction sur erreur, graphique automatique, import de CSV, FastAPI + Docker ; mesuré contre le prompt officiel de BIRD | BIRD test : 11,2 %, à égalité avec la référence (p = 1) · 3,4× plus rapide · requêtes invalides 21 → 4 |

### Semaine 4 · MLOps et mise en production

| # | Projet | Points forts | Résultat clé |
|---|---|---|---|
| 19 | [Suivi d'expériences MLflow](19-experiment-tracking) | 9,3 M de courses de taxi new-yorkaises, **MLflow** (runs, jeux de données, registre, alias), références, ablations et 40 essais Optuna | MAE 3,4 min sur un mois de test (−15 % vs médiane historique par trajet) |
| 20 | [CI/CD d'un modèle](20-model-cicd) | **GitHub Actions** : contrat de données, porte de promotion contre le champion (bootstrap apparié), image Docker, test de fumée, alias MLflow ; le pipeline lui-même évalué | 15/15 candidats et 15/15 livraisons bien classés (4 fautifs bloqués de chaque côté) |
| 21 | [Suivi d'un modèle en production](21-drift-monitoring) | 91 semaines de courses rejouées, **Evidently** (dérive), FastAPI + Prometheus + Grafana, 5 alertes testées avec promtool, 4 politiques de réentraînement comparées | Dérive des entrées : 2 semaines signalées sur 44 dégradées · aucune politique ne bat le modèle de départ |
| 22 | [Optimisation de l'inférence](22-inference-optimization) | DistilCamemBERT affiné sur Allociné, **ONNX Runtime**, quantification **INT8** dynamique et statique, troncatures, latence p95, choix fixé d'avance, image Docker sans PyTorch | p95 61 → 35 ms, modèle ÷ 4 · exactitude test −0,27 pt [−0,42 ; −0,12], dans la marge de 0,5 pt |
| 23 | [Recommandation de jeux vidéo](23-recommender) | Amazon Reviews 2023, **découpage temporel officiel**, popularité récente, ItemKNN, **EASE**, contenu (e5), hybride, service FastAPI | NDCG@10 ×2,1 vs popularité récente (+0,012 [+0,010 ; +0,014]) · limite : aucune nouveauté proposée |
| 24 | ⭐ [Plateforme ML de bout en bout](24-ml-platform) | **Docker Compose** : lac S3 (Garage) avec contrat de données, MLflow sur PostgreSQL, service à rechargement à chaud, Prometheus + Alertmanager, contrôleur qui réentraîne et promeut seul | Démo en direct : 1 promotion (−1,18 min), 1 refus · 0 erreur sur 115 200 requêtes |

**371 tests automatisés** au total, exécutés par la CI GitHub Actions (plus le build et un smoke test
de deux images Docker, et les tests unitaires des règles d'alerte Prometheus avec promtool). Les projets à base de LLM sont testés avec des LLM, des tokeniseurs et des API
factices : la CI n'a besoin ni de GPU, ni de modèle, ni de clé d'API.

## Compétences démontrées

- **ML** : boosting (LightGBM, XGBoost), validation croisée, tuning, calibration, classes déséquilibrées,
  séries temporelles, explicabilité (SHAP), métriques métier (profit, coût, WAPE).
- **Data engineering** : SQL, DuckDB, dbt (staging → marts, incrémental, tests), contrats de données.
- **LLM / IA générative** : RAG (découpage, recherche hybride, reranking), évaluation par LLM juge
  validé contre des annotations, extraction structurée (Pydantic, grammaires JSON), fine-tuning LoRA,
  LLM local (llama.cpp), streaming SSE.
- **Agents** : appel d'outils (function calling) avec boucle écrite à la main, serveur MCP, text-to-SQL
  avec validation statique et exécution en lecture seule, évaluation sur benchmark public (BIRD).
- **Vision et audio** : détection d'objets (YOLO11), segmentation médicale (U-Net, transfert depuis
  ImageNet), transcription (Whisper), diarisation (VAD, empreintes vocales, regroupement).
- **MLOps / production** : FastAPI, Pydantic, Docker multi-étapes et Compose, MLflow (suivi, registre,
  alias), CI/CD de modèle avec porte de promotion, Prometheus, Alertmanager et Grafana, suivi de dérive
  (Evidently), réentraînement automatique, logs structurés, tests de non-régression.
- **Optimisation de l'inférence** : ONNX Runtime, quantification INT8 dynamique et statique, troncature,
  latence p50/p95 mesurée de bout en bout, service sans PyTorch.
- **Recommandation** : popularité récente, ItemKNN, EASE, modèle de contenu, hybride, évaluation sur la
  période suivante.
- **Rigueur** : aucune fuite de données (splits temporels, seuils choisis hors test), test lu une seule
  fois, références simples systématiques, intervalles de confiance et tests appariés, résultats négatifs
  rapportés tels quels, limites documentées.

## Reproduire

```bash
python -m venv .venv && source .venv/bin/activate
bash scripts/download_data.sh            # Telco, Credit Card Fraud, M5, fiches travail-emploi (AgentPublic), SROIE
cd 01-churn-prediction && make install train test
```

Les projets 15 à 18, 22 et 23 téléchargent leurs propres données avec `make data` (construction-safety de
Roboflow 100, Kvasir-SEG, AMI, BIRD Mini-Dev, Allociné, Amazon Reviews 2023). Les projets 19 à 21 et 24
utilisent les courses de taxi de New York (TLC), via `19-experiment-tracking/scripts/get_data.sh`. Le
projet 14 interroge l'API publique Open-Meteo, sans téléchargement.

Les projets 07 à 10, 12, 13, 17 et 18 utilisent un LLM local gratuit (Qwen3-4B, 2,5 Go, sans clé)
servi par llama.cpp sur le port 8080 : `bash scripts/start_llm.sh`. Les scripts de téléchargement passent
par `scripts/telecharger.sh` : si la connexion coupe, relancer la même commande reprend là où elle s'est
arrêtée, et un fichier n'est jamais utilisé incomplet (le modèle est vérifié par son empreinte SHA-256).
Ceux des projets 15 et 16, et Whisper, passent par `huggingface_hub`, qui reprend aussi les fichiers
partiels.

Chaque projet a son README (démarche, résultats, limites) et un `Makefile`.

## Licences

Le code est sous licence **MIT** ([LICENSE](LICENSE)), sauf le projet 15, sous **AGPL-3.0**
([15-object-detection/LICENSE](15-object-detection/LICENSE)) parce qu'il s'appuie sur Ultralytics YOLO
(AGPL-3.0) et que le modèle fourni en est dérivé.

Les données et les modèles tiers ne sont pas redistribués (les scripts les téléchargent) et gardent leur
propre licence :

| Élément | Licence | Projets |
|---|---|---|
| Qwen3-4B-Instruct-2507 (LLM local) | Apache 2.0 | 07 à 10, 12, 13, 17, 18 |
| Whisper (faster-whisper) | MIT | 17 |
| Ultralytics YOLO11 | AGPL-3.0 | 15 |
| Fiches travail-emploi.gouv.fr (AgentPublic) | Licence Ouverte Etalab 2.0 | 07 à 12 |
| AMI, construction-safety (Roboflow 100) | CC BY 4.0 | 17, 15 |
| BIRD Mini-Dev | CC BY-SA 4.0 | 18 |
| Allociné (tblard/allocine) | MIT | 22 |
| Kvasir-SEG, Amazon Reviews 2023 | recherche et enseignement | 16, 23 |
| API Open-Meteo | gratuite pour un usage non commercial | 14 |

Quelques images Kvasir-SEG apparaissent dans les figures du projet 16, dans le cadre d'enseignement prévu
par sa licence.
