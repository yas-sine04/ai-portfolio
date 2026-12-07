# 08 · RAG avancé : découpage, recherche hybride et reranking, mesurés

> Améliorer la récupération du chatbot du projet 07 en comparant objectivement **3 stratégies de
> découpage** et **5 récupérateurs** (BM25, vecteurs, hybride RRF, deux rerankers) sur 110 questions
> annotées. Le choix de la configuration est fait sur une moitié des questions, et le gain est
> mesuré sur l'autre.

**Stack :** Python · rank-bm25 · sentence-transformers (E5, cross-encoders MiniLM et BGE-M3) · NumPy
· pandas · bootstrap apparié · pytest

## Résultats

Sur la moitié **test** des questions (55 questions, jamais utilisées pour un choix), la configuration
retenue bat celle du projet 07 :

| Métrique (test, n = 55) | Projet 07 : récursif + dense | Retenue : taille fixe + hybride + BGE-M3 | Différence appariée (IC 95 %) |
|---|---|---|---|
| **hit@5** (passage pertinent dans le top 5) | 0,727 | **0,873** | **+14,5 pts** [+1,8 ; +27,3], p = 0,03 |
| **MRR@10** | 0,496 | **0,671** | +17,5 pts [+6,5 ; +28,4], p = 0,007 |
| Rappel du contexte@5 | 0,707 | **0,838** | +13,1 pts [+1,0 ; +25,2], p = 0,03 |

Classement complet sur les 110 questions :

| Découpage | Récupérateur | hit@5 (IC 95 %) | MRR | hit@1 | Latence médiane |
|---|---|---|---|---|---|
| taille fixe | hybride + **BGE-M3** (568 M) | **0,882** [0,82 ; 0,94] | **0,714** | 0,600 | 7 554 ms |
| taille fixe | hybride + **MiniLM** (118 M) | 0,855 [0,78 ; 0,92] | 0,684 | 0,564 | 858 ms |
| par intertitres | hybride + MiniLM | 0,818 | 0,675 | 0,573 | 742 ms |
| récursif | hybride + MiniLM | 0,800 | 0,685 | 0,582 | 742 ms |
| taille fixe | hybride RRF | 0,773 | 0,599 | 0,464 | 128 ms |
| récursif | hybride RRF | 0,755 | 0,578 | 0,445 | 128 ms |
| taille fixe | BM25 | 0,745 | 0,574 | 0,464 | 10 ms |
| récursif | BM25 | 0,682 | 0,555 | 0,445 | 9 ms |
| récursif | dense (**projet 07**) | 0,655 [0,56 ; 0,75] | 0,480 | 0,345 | 128 ms |

![Benchmark](reports/figures/benchmark.png)

Ce que disent les comparaisons appariées sur les 110 questions :

- **La recherche hybride est le gain principal** : +10 points de hit@5 par rapport aux vecteurs
  seuls à découpage égal (IC 95 % [+2,7 ; +17,3], p = 0,005), pour un coût de latence négligeable.
- **Le reranking ajoute encore** : avec le découpage à taille fixe, de 0,773 à 0,855 (MiniLM).
- **BGE-M3 contre MiniLM : +2,7 points seulement**, non significatif (IC [0 ; +6,4], p = 0,10), pour
  une latence **9 fois plus élevée** sur CPU (6,9 s contre 0,75 s par requête, `reranker_latency.json`).
  L'assistant de production (projet 12) utilise donc **MiniLM**.
- **Le découpage compte moins que la recherche** : à récupérateur égal, les écarts entre stratégies
  (2 à 5 points) restent dans les intervalles de confiance.

## Démarche

1. **Un jeu de questions annotées, indépendant du découpage.** Pour 120 fiches tirées au hasard, je
   choisis un passage de 400 à 800 caractères (frontières de paragraphes, jamais le début de la
   fiche) et le LLM local écrit une question à laquelle **ce passage** répond, avec ses propres mots.
   La vérité terrain est la **position** du passage dans la fiche : un extrait récupéré est pertinent
   s'il en contient au moins la moitié, quelle que soit la façon dont le corpus a été découpé.
2. **Relecture des 120 questions** avec un outil dédié (`advrag.review`), en notant la raison de
   chaque rejet : 10 questions écartées (passages réduits à une liste de textes de loi, prémisse
   fausse, question non autonome, réponse de référence erronée) et une réponse de référence
   corrigée, d'où 110 questions. La relecture a été faite par Claude (assistant IA) et elle est tracée
   dans `data/questions.jsonl` (`reviewer`, `reject_reason`). L'outil permet à un humain de la refaire.
3. **Biais lexical contrôlé.** Des questions générées à partir d'un passage risquent d'en reprendre
   les mots, ce qui avantagerait BM25. Le prompt impose la reformulation, et je mesure le recouvrement
   lexical (médiane 0,56). BM25 passe bien de 0,52 à 0,87 de hit@5 entre le tiers de questions le moins
   et le plus recopié, alors que l'hybride reste stable (0,67 à 0,81). Les 12 questions **écrites à la
   main** du projet 07 sont aussi évaluées à part (bonne fiche dans le top 5) : de 11 à 12 sur 12
   selon les configurations.
4. **Trois découpages qui conservent les positions** (`chunkers.py`) : taille fixe (1 000
   caractères, recouvrement 150), récursif (paragraphes, puis phrases), et par intertitres avec le
   titre de section en préfixe. Pour ce dernier, l'heuristique de détection prenait des éléments de
   liste pour des titres et produisait 20 % de passages de moins de 400 caractères. J'ai ajouté une
   fusion des sections trop courtes (9 % restants).
5. **Récupérateurs** (`retrievers.py`) : BM25 avec tokenisation française (accents, mots vides,
   pluriels simples), dense E5 multilingue, **fusion RRF** (k = 60, ne dépend que des rangs, donc pas
   besoin de rendre comparables des scores BM25 non bornés et des cosinus), et reranking par
   cross-encoder des 20 meilleurs candidats hybrides.
6. **Protocole contre le biais de sélection.** Choisir la meilleure de 13 configurations puis la
   comparer sur les mêmes questions surestime son gain. Les questions sont donc séparées en deux
   moitiés (graine fixe) : la configuration est choisie sur **dev**, la comparaison avec le projet 07
   est faite sur **test**. BGE-M3, trop coûteux pour être testé partout, n'est évalué qu'avec le
   découpage arrivé en tête sur dev avec MiniLM.

## À retenir

- **Mesurer avant d'optimiser** : la configuration du projet 07, raisonnable en apparence, est
  l'avant-dernière des 13 : elle rate un tiers des passages pertinents.
- **La recherche hybride est le meilleur rapport gain/effort** : quelques lignes (RRF), +10 points,
  quelques millisecondes. Les deux recherches se complètent : à découpage égal, BM25 seul trouve 16
  passages que les vecteurs ratent (souvent des termes rares ou des dates : « Phyt'attitude », CESU,
  SMIC au 1er juin 2026), et les vecteurs seuls en trouvent 13 que BM25 rate (reformulations).
- **Le meilleur modèle n'est pas toujours le bon choix** : BGE-M3 est le plus précis mais son gain sur
  MiniLM n'est pas significatif, et il ajoute 7 s par question sur CPU. Je garde la qualité maximale
  pour l'évaluation (projet 09) et MiniLM pour la production (projet 12).
- **Un jeu d'évaluation se relit** : 8 % des questions générées étaient inutilisables. Sans relecture,
  elles auraient pénalisé tous les systèmes de façon aléatoire.

## Lancer le projet

```bash
make install
make -C ../07-rag-chatbot llm   # serveur LLM local, pour générer les questions
make questions                  # 120 questions (≈ 25 min sur CPU)
make review REVIEWER="Prénom Nom"
make benchmark                  # ≈ 25 min sur CPU (embeddings mis en cache)
make latency                    # latence des deux rerankers
make test                       # 13 tests
```

## Structure

```
08-advanced-rag/
├── src/advrag/
│   ├── chunkers.py       # 3 découpages avec positions (début, fin)
│   ├── retrievers.py     # BM25, dense, RRF, reranking par cross-encoder
│   ├── factory.py        # construit un récupérateur depuis « découpage | récupérateur »
│   ├── questions.py      # génération du jeu de questions par le LLM
│   ├── review.py         # relecture interactive des questions
│   ├── metrics.py        # hit@k, MRR, rappel du contexte, bootstrap apparié
│   ├── benchmark.py      # protocole dev/test, classement, figure
│   └── probe_latency.py  # latence des rerankers
├── data/questions.jsonl  # 120 questions (110 gardées), relecture tracée
└── reports/              # classement, résultats par question, métriques, figure
```

## Limites et pistes

- **Questions générées par un LLM** : même relues, elles ne remplacent pas un journal de vraies
  questions d'utilisateurs, plus courtes et plus ambiguës. Le jeu écrit à la main (12 questions) est
  trop petit pour départager les configurations (toutes entre 11 et 12 sur 12).
- **Critère de pertinence et taille des extraits** : un extrait est pertinent s'il contient la moitié
  du passage de référence, ce qui avantage légèrement les extraits plus longs. Le découpage à taille
  fixe (médiane 996 caractères, contre 872 et 836) en profite peut-être, mais son avance reste dans les
  intervalles de confiance.
- **Un seul passage pertinent par question** : une autre fiche qui répond aussi est comptée comme une
  erreur, ce qui sous-estime tous les systèmes de la même façon.
- **55 questions de test** : l'intervalle du gain final est large (+2 à +27 points). Le gain est
  réel mais son ampleur est imprécise.
- Pistes : expansion de requête (HyDE), embeddings plus gros (multilingual-e5-base ou large), reranker
  distillé ou servi sur GPU, réglage de k et du nombre de candidats.
