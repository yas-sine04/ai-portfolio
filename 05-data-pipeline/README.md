# 05 · Entrepôt de données retail : ingestion, dbt et DuckDB

> Transformer 47 M de lignes brutes de ventes Walmart en un entrepôt de données fiable et testé
> (faits, dimensions, marts métier) prêt pour la BI et le machine learning. Le pipeline est
> reproductible et incrémental.

**Stack :** dbt-core · DuckDB · Python (contrats de données, orchestration) · SQL · pytest

## Ce que fait le pipeline

```mermaid
flowchart LR
    A[Parquet bruts<br/>47 M lignes] -->|contrats de données<br/>schéma, nulls, doublons| B[(raw)]
    B --> C[staging<br/>typage, nommage]
    C --> D[intermediate<br/>prix de référence,<br/>ventes enrichies]
    D --> E[fct_sales_daily<br/>incrémentale, 46,8 M lignes]
    D --> F[dim_date · dim_stores<br/>dim_products]
    E --> G[mart_store_weekly<br/>mart_abc_products<br/>mart_promo_uplift<br/>mart_snap_effect]
    G --> H[exports Parquet]
```

1. **Ingestion** (`pipeline/ingest.py`). Chaque fichier est validé contre un **contrat** (colonnes,
   types, valeurs nulles interdites, unicité de la clé) **avant** chargement. Un fichier non conforme
   arrête le pipeline. L'ingestion est **idempotente** : un fichier déjà chargé (même empreinte)
   n'est pas rechargé, et chaque chargement est journalisé dans `raw._ingestion_log`.
2. **Transformations dbt** (`retail_dw/`) en trois couches (staging, intermediate, marts) :
   **14 modèles**, dont une table de faits **incrémentale** (`delete+insert` avec 7 jours de
   recouvrement pour absorber les corrections tardives).
3. **47 tests de qualité dbt** : unicité, non-nullité, intégrité référentielle faits → dimensions,
   valeurs acceptées, bornes, cohérence `revenue = units × price`. S'y ajoute une
   **réconciliation source ↔ faits** : aucune unité perdue. Les tests génériques sont écrits à la
   main (`macros/generic_tests.sql`), sans package externe.
4. **Exports** des marts en Parquet pour les consommateurs (BI, notebooks, modèles ML).

| Exécution (4 cœurs) | Durée |
|---|---|
| Premier chargement complet (`--full-refresh`) | ~60 s |
| Exécution incrémentale (sources inchangées) | **~40 s** |

## Ce que les marts révèlent

**Classification ABC (Pareto)** : **39 % des articles font 80 % du chiffre d'affaires** et 30 %
n'en font que 5 %. Ces articles C sont les candidats au déréférencement.

**Effet des jours SNAP** (aide alimentaire fédérale) sur les ventes alimentaires :

| État | Hausse FOODS | Hausse HOBBIES / HOUSEHOLD |
|---|---|---|
| Wisconsin | **+30 %** | +2 à +4 % |
| Texas | +16 % | +2 à +3 % |
| Californie | +10 % | +3 à +4 % |

L'effet est spécifique à l'alimentaire et varie fortement selon l'État.
→ Les stocks alimentaires doivent être planifiés selon le calendrier SNAP de chaque État.

**Promotions** (prix < 95 % du prix médian de l'article, comparaison de chaque article avec lui-même) :
hausse médiane de +30 % (FOODS_1) et +21 % (FOODS_3), mais quasi nulle pour HOUSEHOLD_2 (+0,6 %)
malgré une remise moyenne de 20 %. → Les promotions sur ce rayon détruisent de la marge.

**Croissance 2015** : CA_3 est le plus gros magasin (7,0 M$, +4,7 % sur un an), CA_2 celui qui
progresse le plus (+26,7 %).

## Lancer le projet

```bash
# Python 3.10 à 3.12 (contrainte de dbt)
pip install -e ".[dev]"
bash ../scripts/download_data.sh
python -m pipeline.run --full-refresh     # ingestion + dbt build + exports
python -m pipeline.run                    # exécution incrémentale
python -m pytest -q                       # 13 tests, dont 5 de bout en bout
make docs                                 # documentation dbt et graphe de lignage (http://localhost:8081)
```

## Tests

- **Unitaires** : contrats (colonne manquante, valeurs nulles, doublons, mauvais type → rejet),
  idempotence de l'ingestion, empreinte des fichiers.
- **De bout en bout** : un mini jeu M5 synthétique traverse tout le pipeline (ingestion + 14 modèles
  + 47 tests dbt). On vérifie la réconciliation des totaux, le contenu des marts, qu'une seconde
  exécution ne duplique rien, et qu'une source corrompue **arrête** le pipeline.

## Structure

```
pipeline/
  contracts.py     contrats de données vérifiés avant chargement
  ingest.py        chargement idempotent + journal d'ingestion
  run.py           orchestration : ingest -> dbt build -> exports + rapport JSON
retail_dw/         projet dbt
  models/staging/       typage et nommage des sources
  models/intermediate/  prix de référence, ventes enrichies (promo, SNAP, CA)
  models/marts/         faits, dimensions, marts métier
  macros/               tests génériques maison
  tests/                tests singuliers (réconciliation, ABC, qualité source)
```

## Limites

- L'effet promo mesuré est une **corrélation** : une baisse de prix peut coïncider avec une saison
  forte. Une mesure causale demanderait des magasins témoins (différence de différences).
- L'orchestration est un script Python. En production, on brancherait `pipeline.run` sur Airflow,
  Dagster ou Prefect, avec planification et alertes.
