# 13 · Agent à outils : calculatrice, SQL et Wikipédia

> Un LLM local de 4 milliards de paramètres qui **appelle des outils** (function calling) au lieu
> d'inventer : une calculatrice sûre, une base SQL en lecture seule et Wikipédia. Boucle d'agent écrite
> à la main, avec ses garde-fous, et un benchmark de 44 questions dont toutes les réponses sont
> calculées ou vérifiées dans les sources.

**Stack :** Python · llama.cpp (Qwen3-4B, API compatible OpenAI, appel d'outils) · DuckDB · sqlglot ·
API MediaWiki · httpx · rich · pytest

## Résultats

Benchmark de **44 questions**, exécuté **une seule fois** après la mise au point sur un jeu séparé de 7
questions. Même modèle, même température (0), mêmes questions : avec ou sans outils. Une réponse est juste
si le nombre est dans la tolérance (0,01 par défaut) ou si le texte contient la bonne réponse.
IC 95 % de Wilson entre crochets.

| Type de question | Agent avec outils | Même modèle sans outils |
|---|---|---|
| Calcul (n = 12) | **12/12** | 7/12 |
| SQL sur la base clients (n = 12) | **12/12** | 0/12 |
| Faits tirés de Wikipédia (n = 12) | **10/12** | 4/12 |
| Multi-outils (n = 8) | **6/8** | 2/8 |
| **Total (n = 44)** | **40/44 = 90,9 %** [79 ; 96] | 13/44 = 29,5 % [18 ; 44] |
| Latence médiane (90ᵉ centile) | 27 s (96 s) | 17 s (50 s) |
| Appels au modèle par question (moyenne) | 2,8 | 1 |

![Exactitude par catégorie](reports/figures/exactitude_par_categorie.png)

**Test de McNemar apparié** : l'agent a raison seul sur 27 questions, le modèle sans outils sur aucune
(p < 0,0001). Les questions SQL sont impossibles sans accès à la base : **sur les 28 questions qui
n'en ont pas besoin** (calcul et faits), 26/28 contre 13/28, avec 13 questions gagnées par l'agent
seul et 0 par le modèle sans outils (p = 0,0002).

**Ce que font les outils** (88 appels sur le benchmark) :
- **0 erreur d'outil non rattrapée.** Les 4 erreurs viennent toutes de la même question : le modèle invente
  des titres d'articles (« Création Michelin »), reçoit l'erreur, se corrige avec la recherche, et
  répond juste (87 ans) mais en touchant la limite d'étapes.
- **Sans outil, le modèle invente :** « Jean Cocteau » a fondé le Festival d'Avignon, « la ligne 14 n'a
  jamais été inaugurée », 352 738 367 au lieu de 352 236 667 pour 48 793 × 7 219. Sur 4 des 44
  questions, il se perd dans un calcul en LaTeX et atteint la limite de 600 jetons avant de répondre.
- **Latence par type** (médiane) : calcul 12 s, SQL 23 s, Wikipédia 55 s, multi-outils 121 s, sur CPU.

**Les 4 échecs de l'agent**, tous lus dans les traces (`data/runs/test/agent/`) :

| Question | Ce qui s'est passé |
|---|---|
| m01 : ratio des taux de résiliation mensuel / deux ans | Le SQL rapporte les résiliés de chaque contrat au total des résiliés (1 869) au lieu du nombre de clients du contrat, puis la division est faite de tête |
| m03 : manque à gagner sur 12 mois | Moyenne arrondie à 4 décimales avant de multiplier : 1 669 569,48 au lieu de 1 669 570,20 |
| w06 : reconnaissance pontificale de l'école de médecine de Montpellier | Le modèle lit le mauvais article, puis répond honnêtement que l'information est absente (pas d'invention) |
| w07 : population de Mende | Le modèle **écrit l'appel d'outil comme du texte** au lieu d'un appel structuré : la réponse est l'appel lui-même |

## Démarche

1. **Outils** (`src/agent/tools/`). Chacun = un nom, une description pour le modèle, un JSON Schema et une
   fonction Python. `Tool.run` valide les arguments (requis, inconnus, JSON invalide), ne lève jamais
   d'exception et renvoie l'erreur au modèle sous forme de texte pour qu'il se corrige.
   - **Calculatrice** : l'expression est analysée en arbre syntaxique et seuls nombres, opérateurs et
     une liste blanche de fonctions sont évalués. Pas d'`eval`, exposant plafonné (`9**9**9` refusé),
     espaces de milliers et `×`, `÷`, `^` acceptés.
   - **SQL** : trois protections indépendantes. L'analyse sqlglot accepte une seule instruction de
     lecture et refuse écritures, `ATTACH`, `PRAGMA`, `COPY` et `read_csv`. La connexion DuckDB est en
     lecture seule, sans accès aux fichiers externes. Enfin, le résultat est limité à 50 lignes et la
     requête est interrompue après 10 s. `sql_schema` décrit les colonnes et leurs valeurs possibles.
     La base est le jeu Telco du projet 01 (7 043 clients réels).
   - **Wikipédia** : recherche, puis lecture d'un article (passages contenant les mots demandés).
     Chaque réponse de l'API est mise en cache avec son numéro de révision, d'où un benchmark
     **rejouable à l'identique** (`--offline-wiki`) alors que Wikipédia change tous les jours. Les
     requêtes sont espacées d'au moins 1 s, avec nouvelle tentative sur 429.
2. **Boucle d'agent** (`agent.py`, sans framework, environ 130 lignes avec le prompt). Le modèle choisit ses outils,
   reçoit les résultats, recommence. Au plus 6 appels au modèle ; au-delà, une réponse finale est exigée
   sans outils. Un appel identique n'est pas réexécuté (seuls les succès sont mémorisés : une erreur
   réseau doit pouvoir être retentée). Les sorties sont tronquées à 3 000 caractères.
3. **Benchmark** (`benchmark_spec.py`, `build_benchmark.py`). **Aucune vérité terrain saisie à la main
   quand elle peut être calculée** :
   - calculs : valeur de l'expression Python ;
   - SQL : requête de référence exécutée sur la base ;
   - Wikipédia : la phrase-preuve relevée dans l'article doit figurer dans la révision lue, sinon la
     construction échoue (révision enregistrée).
4. **Notation** (`scoring.py`). Elle lit la ligne « RÉPONSE : … » et accepte les nombres à la française
   (12 464 ; 42,71) ou à l'anglaise (352,236,667), ainsi qu'un pourcentage écrit en fraction. Le texte
   est comparé sans accents ni majuscules. La note est recalculée à chaque rapport depuis la réponse
   brute conservée.
5. **Mise au point sur le jeu de dev uniquement** (`reports/mise_au_point_dev.json`), 4 versions du
   prompt :

   | Version | Agent (dev) | Ce qu'on a appris |
   |---|---|---|
   | v1 | 5/7 | Le modèle lit « L'architecte du viaduc est le britannique Norman Foster » et répond Michel Virlogeux (sa mémoire) ; il prend 300 m de mémoire pour la tour Eiffel |
   | v2 : chercher les faits avant de calculer, les outils priment | 5/7 | La tour Eiffel est réglée ; Virlogeux persiste |
   | v3 : recopier la phrase-preuve | 5/7 | **Abandonnée** : le modèle invente une citation (« Conçu par Michel Virlogeux ») |
   | v4 : format des nombres corrigé | **6/7** | « Nombres sans séparateur de milliers » faisait écrire 89,15 → **8915** (la virgule décimale prise pour un séparateur). Retenue |

   Le benchmark n'a été exécuté qu'avec la v4. La même consigne de format est donnée au modèle sans
   outils.

## À retenir

- **Les outils transforment un petit modèle** : de 30 % à 91 % de réponses exactes. Les questions de
  calcul et de faits suffisent à le montrer (13/28 → 26/28), sans compter le SQL qui est impossible
  sans outil.
- **Le modèle n'obéit pas toujours au prompt** : sur les 8 questions multi-outils, il n'a jamais appelé
  la calculatrice malgré la consigne. Il fait le calcul en SQL (correct) ou de tête (une division
  fausse).
- **Sa mémoire peut l'emporter sur l'outil** : sur le dev, il lit « Norman Foster » et répond
  « Virlogeux ». Lui demander de citer sa preuve a produit une **citation inventée**, pas une meilleure
  réponse.
- **Une consigne de format mal écrite coûte autant qu'une erreur de raisonnement** : « sans séparateur de
  milliers » a fait écrire 89,15 → 8915. On ne l'a vu qu'en lisant les traces.
- **Le format d'appel d'outil n'est pas garanti** : un appel a été émis comme du texte (w07). En
  production, il faudrait détecter ce cas et relancer.
- Des garde-fous **indépendants** valent mieux qu'un seul : le SQL est refusé par l'analyseur, et même
  sans lui la connexion est en lecture seule (testé).

## Lancer le projet

```bash
make install         # pip install -e ".[dev]"
make data            # CSV Telco (projet 01) → base DuckDB
make test            # 75 tests, sans LLM ni réseau (faux modèle scripté, faux Wikipédia)
```

Avec le serveur LLM local des projets précédents (llama.cpp sur le port 8080) :

```bash
toolagent "Quel est le taux de résiliation des clients en contrat mensuel ?"
toolagent                                  # mode interactif, avec la trace des outils
toolagent --sans-outils "Combien font 48 793 × 7 219 ?"
make report          # régénère rapport et figure depuis les exécutions en cache, sans LLM
make eval            # réexécute le benchmark (environ 55 min sur CPU)
```

Un autre serveur compatible OpenAI (vLLM ou un fournisseur hébergé) s'utilise avec `LLM_BASE_URL`,
`LLM_MODEL` et `LLM_API_KEY`.

## Structure

```
src/agent/
  tools/            base.py (Tool, validation), calculator.py, sql.py, wikipedia.py
  agent.py          boucle d'agent, prompt, garde-fous
  client.py         client chat compatible OpenAI (appel d'outils)
  data.py           base DuckDB des clients Telco
  benchmark_spec.py questions (test et dev) et façon d'obtenir la vérité terrain
  build_benchmark.py vérités terrain calculées, preuves Wikipédia vérifiées
  scoring.py        lecture et notation des réponses
  evaluate.py       agent vs sans outils, McNemar, figure
  cli.py            démo en ligne de commande (rich)
data/benchmark.jsonl, data/dev.jsonl    questions avec vérité terrain et source
data/wiki_cache/    réponses de l'API Wikipédia (révisions figées)
data/runs/          toutes les traces : test, dev (v4) et versions abandonnées (dev_v1 à dev_v3)
reports/            eval_test.json, eval_dev.json, mise_au_point_dev.json, figure
```

## Limites et pistes

- **44 questions** : les intervalles restent larges par catégorie (Wikipédia : 10/12, IC [55 ; 95]).
  Pour comparer deux variantes d'agent, il faudrait plusieurs centaines de questions.
- Questions écrites par nous, en français, sur des faits choisis pour être vérifiables. Les vraies
  questions d'utilisateurs sont plus ambiguës.
- La notation numérique accepte la réponse si **l'un** des nombres de la ligne RÉPONSE est juste : un
  modèle qui en énumère plusieurs serait avantagé. Les traces montrent des lignes d'un seul nombre.
- Le modèle sans outils n'est pas une référence « forte » pour le SQL : il n'a pas la base. Pour le
  calcul et les faits, c'est la comparaison honnête « même modèle, avec ou sans outils ».
- Pistes : détecter les appels d'outils émis en texte et relancer ; faire calculer les ratios en SQL ou
  forcer la calculatrice ; mesurer la variance sur plusieurs exécutions à température non nulle ; un
  modèle plus grand pour la planification multi-outils (121 s médian aujourd'hui).
