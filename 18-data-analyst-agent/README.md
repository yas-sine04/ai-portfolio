# 18 · Agent analyste de données : questions en langage naturel sur une base SQL

> On pose une question en français ou en anglais sur une base SQLite, ou sur un CSV qu'on importe.
> L'agent écrit la requête SQL, la vérifie, l'exécute en lecture seule et la corrige si elle échoue. Il
> renvoie ensuite le tableau, un graphique choisi selon la forme du résultat et une phrase de réponse.
> Tout tourne en local avec un LLM de 4 milliards de paramètres, derrière une API FastAPI et une interface
> web, en Docker. L'agent est mesuré contre le prompt officiel de BIRD, la référence du domaine. Il fait
> **jeu égal sur le test** : 18/160 questions justes chacun. Il ne gagne donc pas en précision, mais il est
> 3,4 fois plus rapide et ne produit presque plus de requêtes invalides.

**Stack :** Python · llama.cpp (Qwen3-4B-Instruct-2507, Q4_K_M) · sqlglot · SQLite (lecture seule,
autorisateur) · FastAPI · pandas · matplotlib · Docker Compose · BIRD Mini-Dev · SciPy · pytest

![Interface web](reports/figures/interface_web.png)

*Question posée dans l'interface, sur le CSV [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
importé. Les trois taux ont été vérifiés avec pandas.*

## Résultats

**Benchmark.** [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) (CC BY-SA 4.0),
version 2026, dialecte SQLite :

- 500 questions sur 11 bases réelles (écoles de Californie, banque tchèque, Formule 1, cartes à jouer,
  examens médicaux…) ;
- 91 % des questions sont classées « challenging » ;
- chaque question a une « évidence » (définition métier) et une requête de référence.

**Métrique.** C'est la métrique officielle, l'exactitude d'exécution (EX) : une réponse est juste si
l'ensemble de ses lignes de résultat est identique à celui de la requête de référence. Une erreur, un refus
ou un dépassement de délai comptent faux.

**Protocole.**

- **Découpage.** Il a été tiré avant tout essai, stratifié par base (graine 0) :
  - **dev** : 99 questions, qui servent à tous les choix ;
  - **test** : 401 questions.
- **Sous-ensemble évalué.** Évaluer les 401 questions de test avec les deux systèmes aurait pris environ
  19 h de CPU (latences mesurées). J'en évalue donc 160 :
  - tirées elles aussi avant tout essai (graine 0), stratifiées par base × difficulté ;
  - lues une seule fois, avec l'agent figé.

**Systèmes comparés.** Même modèle, même serveur, température nulle :

| Système | Ce qu'il reçoit | Appels au LLM |
|---|---|---|
| **Prompt officiel BIRD** (référence) | Le prompt publié par BIRD, envoyé tel quel : schéma annoté avec exemples de valeurs, évidence, consignes, raisonnement pas à pas | 1 |
| **Agent** | Même schéma officiel et même évidence, plus les valeurs de la base citées dans la question. Ensuite : validation statique, exécution, et correction si erreur ou résultat vide | 1 à 3 |

### Test (160 questions, lues une fois)

| Système | EX [IC 95 % de Wilson] | Erreurs SQL, refus, délais | Résultat vide | Latence médiane (moyenne) | Tokens générés / question |
|---|---|---|---|---|---|
| Prompt officiel BIRD | **11,2 %** (18/160) [7,2 ; 17,1] | 21 | 5 | 96 s (122 s) | 618 |
| **Agent** | **11,2 %** (18/160) [7,2 ; 17,1] | **4** | 8 | **28 s** (49 s) | **186** |

Test de McNemar apparié : 10 questions justes pour l'agent seul, 10 pour la référence seule, p = 1,0.

![Exactitude sur le test](reports/figures/exactitude_test.png)

![Issue de chaque question sur le test](reports/figures/issues_test.png)

- **Aucun gain de précision.** Sur le dev, l'agent faisait mieux (13 contre 8 sur 99), mais l'écart n'était
  pas significatif (p = 0,23). Il ne se reproduit pas sur le test. Les deux systèmes ne réussissent pas
  les mêmes questions : chacun en a 10 que l'autre rate.
- **Les requêtes invalides disparaissent presque**, de 21 à 4. La validation et la boucle de correction
  font leur travail : une colonne inexistante ou une erreur de syntaxe est renvoyée au modèle, qui
  corrige. Mais les requêtes réparées tombent presque toutes dans « résultat faux » (116 → 130) : une
  requête qui s'exécute n'est pas une requête juste.
- **3,4 fois plus rapide.**
  - Le prompt officiel demande un raisonnement pas à pas : 618 tokens générés par question en moyenne,
    contre 186 pour l'agent.
  - Sur CPU, c'est la génération qui coûte. L'agent lit davantage (3 461 tokens de prompt contre 2 622,
    à cause des valeurs ajoutées et des tours de correction), mais la lecture est rapide.
  - Au total, 2,2 h pour les 160 questions, contre 5,4 h.
- **Pourquoi les réponses sont fausses** (`scripts/analyse_erreurs.py`, qui ré-exécute chaque requête) :

  | Forme de la réponse fausse (test) | Référence | Agent |
  |---|---|---|
  | Mêmes colonnes et même nombre de lignes, autres valeurs | 86 | 94 |
  | Mêmes colonnes, autre nombre de lignes | 25 | 33 |
  | Autre nombre de colonnes | 3 | 3 |
  | Écart d'arrondi seulement (compté faux, comme dans la métrique officielle) | 2 | 0 |
  | Colonnes en trop (la bonne réponse est dedans) | 0 | 0 |

  Les échecs ne sont pas des problèmes de format. Le modèle répond à la bonne question, avec la bonne
  forme, mais avec un mauvais calcul : filtre manquant ou en trop, jointure qui duplique des lignes,
  mauvaise colonne, mauvaise agrégation. C'est la compréhension du schéma et de la question qui
  manque à un modèle de 4 milliards de paramètres, pas la mise en forme.

**Ordre de grandeur.** Le tableau de BIRD donne les scores du même prompt fixe sur les 500 questions
SQLite :

- Qwen3.6-35B-A3B (35 milliards de paramètres) : 21,2 % ;
- Claude Haiku 5.5 : 59,6 % ;
- meilleur modèle du tableau : 90 %.

Mes 11 % avec un modèle de 4 milliards de paramètres quantifié en 4 bits, sur un sous-ensemble, sont
cohérents avec cette échelle. Ces chiffres ne sont pas directement comparables : ce ne sont ni les mêmes
questions, ni la même quantification.

### Dev (99 questions) : ablations et choix

| Système | EX [IC 95 %] | Erreurs SQL, refus, délais | Latence médiane |
|---|---|---|---|
| Prompt officiel BIRD | 8,1 % (8/99) [4,2 ; 15,1] | 11 | 126 s |
| **Agent** (retenu) | **13,1 %** (13/99) [7,8 ; 21,2] | 7 | 36 s |
| Agent sans les valeurs citées | 12,1 % (12/99) [7,1 ; 20,0] | 5 | 31 s |
| Agent sans correction (1er essai seulement) | 11,1 % (11/99) [6,3 ; 18,8] | 16 | 30 s |
| Agent, consignes v2 (écartées) | 12,1 % (12/99) [7,1 ; 20,0] | 6 | 31 s |

![Exactitude sur le dev](reports/figures/exactitude_dev.png)

- **Valeurs citées** (+1 question). Pour 68 questions sur 99, l'agent retrouve dans la base des valeurs
  citées dans la question : « Locally funded », un nom de pilote… Il les donne au modèle avec leur table
  et leur colonne. L'apport mesuré est d'une question, dans le bruit.
- **Correction** (+2 questions). Elle fait passer les erreurs, refus et délais de 16 à 7. En contrepartie,
  on compte +2 réponses justes et +7 réponses fausses : le même phénomène que sur le test.
  - L'ablation « sans correction » n'est pas un run séparé. Elle ré-exécute le premier essai de chaque
    trace de l'agent.
  - À température nulle, c'est exactement l'appel qu'aurait fait un agent sans correction.
- **Consignes v2, écartées.** J'ai lu un échantillon d'erreurs de dev. Plusieurs comptes et sommes étaient
  gonflés par une jointure qui duplique des lignes. J'ai donc essayé des consignes supplémentaires :
  EXISTS ou IN plutôt qu'une jointure, COUNT(DISTINCT…), « applique toutes les conditions et aucune
  autre ».
  - La règle était fixée d'avance : garder v2 seulement si elle bat v1 sur le dev.
  - Résultat : 12 contre 13. L'agent est figé en v1, puis le test est lancé.
- **Plafond de tokens de la référence.** Le premier run de la référence plafonnait la réponse à 800 tokens,
  et une réponse était coupée au milieu du raisonnement. J'ai relevé le plafond à 1 500 tokens avant le test.
  - Le prompt officiel fait raisonner le modèle longuement : 4 réponses de dev et 11 de test restent
    coupées à 1 500 tokens.
  - Pour vérifier que ce plafond ne pénalise pas la référence, `scripts/sensibilite_budget.py` relance ces
    15 questions avec tout le contexte restant (4 700 à 7 300 tokens). 13 réponses se terminent
    normalement, mais une seule devient juste (test, question 392).
  - Avec ce budget, la référence ferait 8/99 sur le dev (inchangé) et 19/160 sur le test, contre 18 pour
    l'agent. La conclusion d'égalité tient : McNemar 11 contre 10, p = 1,0.
  - Côté agent, une seule réponse de test (question 40) a atteint le plafond de 800 tokens par appel.

## Architecture

```mermaid
flowchart LR
    U[Interface web<br/>ou client API] -->|question · import CSV| A
    subgraph app [Conteneur API · FastAPI, non-root]
        A[Clé d'API<br/>optionnelle] --> S[Schéma décrit<br/>+ valeurs citées<br/>retrouvées dans la base]
        S --> AG{Boucle de l'agent<br/>3 appels au plus}
        AG -->|SQL proposé| G[Validation sqlglot<br/>un seul SELECT ou WITH,<br/>tables connues]
        G -->|erreur expliquée| AG
        G --> DB[(SQLite en lecture seule<br/>+ autorisateur,<br/>délai et plafond de lignes)]
        DB -->|erreur ou résultat vide| AG
        DB --> R[Tableau, graphique<br/>selon la forme du résultat,<br/>phrase de réponse]
        R --> J[(Journal d'audit<br/>JSONL)]
    end
    AG <-->|API OpenAI| L[Conteneur LLM<br/>llama.cpp · Qwen3-4B]
    R <-->|phrase| L
```

Deux barrières indépendantes protègent la base : la validation refuse tout ce qui n'est pas une lecture, et
SQLite, ouverte en lecture seule avec un autorisateur, refuserait une écriture même si la validation la
laissait passer.

## Démarche

1. **Une référence sérieuse.** Comparer l'agent à un prompt « naïf » écrit par moi aurait été facile à
   battre. Je compare donc au prompt officiel publié avec BIRD, envoyé tel quel, au même modèle.
2. **Le schéma pour le modèle** (`schema.py`). L'évaluation utilise le schéma officiel de BIRD, pour que
   les deux systèmes partent de la même information. L'application, elle, construit sa propre
   description pour toute base, y compris un CSV importé : une ligne par colonne, avec type, clé,
   description si elle existe et trois valeurs réelles. Les valeurs montrent au modèle le format exact
   ('1998-03-01', 'F', 'Locally funded').
3. **Retrouver les valeurs citées.** Un index des valeurs textuelles courtes de la base, normalisées, est
   cherché par suites de mots dans la question. Deux garde-fous évitent les faux amis :
   - un mot isolé de moins de 4 lettres est ignoré ;
   - un nom propre n'est retenu que s'il porte une majuscule dans la question (« best » ne doit pas
     désigner M. Best).
4. **Sécurité en profondeur.** Le LLM écrit du SQL, il ne doit donc jamais pouvoir modifier ou exfiltrer
   quoi que ce soit.
   - `guard.py` (sqlglot) n'accepte qu'une seule instruction SELECT/WITH. Il refuse l'écriture, le DDL,
     PRAGMA, ATTACH, les fonctions dangereuses et les tables inconnues. Le message d'erreur est renvoyé
     au modèle.
   - `db.py` ouvre la base en lecture seule (`mode=ro`) et installe un autorisateur SQLite. Même une
     requête qui passerait la validation serait refusée par la base. Un test le vérifie en contournant
     la validation.
   - Chaque requête a un délai maximal (20 s) et un plafond de lignes.
5. **La boucle de l'agent** (`agent.py`). Au plus 3 appels :
   - une erreur de validation ou de SQLite est renvoyée au modèle avec une consigne de correction ;
   - un résultat vide aussi, avec un rappel sur l'orthographe des valeurs et le format des dates ;
   - si le modèle renvoie deux fois la même requête, le résultat vide est accepté.
6. **De la réponse à l'utilisateur** (`service.py`, `chart.py`) :
   - le graphique dépend de la forme du résultat : indicateur pour une valeur, courbe pour une série
     datée, barres pour 2 à 30 catégories, sinon tableau seul ;
   - la phrase de réponse est générée à partir du résultat uniquement ;
   - chaque question est inscrite dans un journal d'audit JSONL : question, requête exécutée, nombre de
     lignes, latence.
7. **Production.** API FastAPI :
   - santé, liste des bases, schéma, question, import de CSV ;
   - clé d'API optionnelle (`X-API-Key`).

   Interface web sans framework. Image Docker non-root avec healthcheck. Docker Compose lance le serveur
   LLM et l'API.
8. **Protocole d'évaluation.**
   - Découpage puis sous-ensemble de test tirés avant tout essai.
   - Chaque choix (correctif de plafond, consignes v2) fait sur le dev, avec une règle fixée d'avance.
   - Test lu une fois. IC de Wilson et test de McNemar apparié.
   - Chaque réponse est sauvegardée dans `data/runs/` (une question par fichier), ce qui permet de
     reprendre après une interruption et de recalculer tous les chiffres.

## À retenir

- **Une boucle de correction réduit les erreurs, pas les fautes.** Renvoyer l'erreur SQLite au modèle
  supprime presque toutes les requêtes invalides (21 → 4). Mais une requête qui s'exécute n'est pas
  juste : la précision n'a pas bougé. Compter « requêtes sans erreur » comme un succès aurait donné une
  fausse impression de progrès.
- **Le dev mentait un peu.** +5 questions sur 99 au dev, 0 sur 160 au test. Avec p = 0,23 au dev, ce gain
  n'était pas établi au départ, et le test, lu une seule fois, ne l'a pas confirmé.
- **Le raisonnement long coûte cher sur CPU, sans rapporter ici.** Le prompt officiel génère trois fois
  plus de tokens pour la même précision. Pour un service interactif, c'est 28 s contre 96 s.
- **La limite est le modèle, pas l'outillage.** Presque toutes les réponses fausses ont la bonne forme et
  un mauvais calcul. Pour gagner en précision, il faut un modèle plus capable, ou une étape qui vérifie le
  sens de la requête (exploration des données, vote entre plusieurs requêtes), pas davantage de garde-fous.

## Lancer le projet

```bash
pip install -e ".[dev]"
make data                 # BIRD Mini-Dev : questions (Hugging Face) + bases SQLite (archive officielle, 800 Mo)
bash ../scripts/start_llm.sh   # serveur llama.cpp sur le port 8080 (voir le README racine)
make serve                # API + interface web sur http://127.0.0.1:8000
```

En ligne de commande, sur une base SQLite ou directement sur un CSV :

```bash
analyst data/raw/bird/dev_databases/formula_1/formula_1.sqlite "Which driver won the most races in 2008?"
analyst ventes.csv "Chiffre d'affaires par mois" --precision "le CA est la somme de montant"
```

Avec Docker (serveur LLM + API) :

```bash
docker compose up --build      # puis http://localhost:8000
```

API :

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"database": "formula_1", "question": "How many races were held in 2009?"}'
curl -s -F file=@ventes.csv localhost:8000/api/upload          # → {"database": "import_ventes"}
```

Reproduire l'évaluation (environ 8 h sur 4 cœurs CPU pour le test) :

```bash
make split          # dev 99 / test 401, puis python -m analyst.evaluate subset (160 questions de test)
make eval-dev       # référence, agent et ablations sur le dev
make eval-test      # référence et agent sur les 160 questions de test
make figures
PYTHONPATH=src python scripts/analyse_erreurs.py
PYTHONPATH=src python scripts/sensibilite_budget.py   # réponses coupées de la référence (plusieurs heures sur CPU, reprise possible)
make test           # 38 tests, avec un LLM factice : ni modèle ni réseau
```

Exemples de réponses brutes de l'API : [`examples/`](examples).

## Structure

```
src/analyst/
  agent.py      boucle question → SQL validé → exécution → correction (3 appels au plus)
  schema.py     description de la base pour le LLM, index des valeurs citées dans la question
  guard.py      extraction du SQL dans la réponse du LLM, validation statique (sqlglot)
  db.py         exécution en lecture seule : mode=ro, autorisateur SQLite, délai, plafond de lignes
  service.py    catalogue des bases, import de CSV, réponse complète, journal d'audit
  chart.py      choix du graphique selon la forme du résultat, rendu PNG
  api.py        API FastAPI (+ interface web)
  cli.py        commande `analyst`
  llm.py        client du serveur llama.cpp (API compatible OpenAI)
  evaluate.py   découpage, runs, ablation déduite, rapport (EX, Wilson, McNemar)
  figures.py    figures du rapport
web/index.html  interface web
scripts/        téléchargement de BIRD, analyse des réponses fausses, sensibilité au plafond de tokens
data/runs/      une réponse par question et par système (rapports recalculables)
reports/        bird_dev.json, bird_test_eval.json, analyse_erreurs.json, sensibilite_budget.json, figures/
examples/       réponses brutes de l'API
tests/          38 tests (garde-fous, lecture seule, boucle de correction, API, évaluation)
```

## Limites et pistes

- **Précision faible.** Une question sur neuf est juste sur un benchmark difficile. C'est utilisable comme
  assistant qui propose une requête lisible et vérifiable, pas comme source de chiffres sans relecture.
  L'interface affiche toujours la requête exécutée pour cette raison.
- **Évaluation limitée.**
  - 160 questions de test : l'IC de chaque système va de 7 à 17 %.
  - Un seul modèle, sans variation de la graine ni de la température.
  - Les 241 autres questions de test restent inutilisées, ce qui permettra de mesurer une version future
    sans toucher aux 160.
- **La phrase de réponse est rédigée par un petit modèle.** Elle peut être maladroite : « biannuels » pour
  des contrats de deux ans, « croissance pourcentuelle » dans `examples/`. Les nombres viennent du
  résultat, mais la formulation n'est pas évaluée.
- **SQLite seulement.** Le dialecte est fixé dans la validation (sqlglot sait en traiter d'autres) et
  l'import de CSV crée une base SQLite. Pour PostgreSQL, il faudrait un rôle en lecture seule côté
  serveur à la place de l'autorisateur.
- **Grandes bases.** Le schéma complet entre dans le prompt (jusqu'à environ 5 000 tokens ici). Pour
  des centaines de tables, il faudrait d'abord sélectionner les tables pertinentes.
- **Pistes pour la précision**, à mesurer sur le dev puis sur les 241 questions de test restantes :
  - générer plusieurs requêtes et voter sur leurs résultats (auto-cohérence) ;
  - laisser l'agent explorer la base avant de répondre (valeurs distinctes, comptes) ;
  - un modèle plus gros si le matériel le permet.
