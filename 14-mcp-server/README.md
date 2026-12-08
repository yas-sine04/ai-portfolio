# 14 · Serveur MCP météo (Open-Meteo)

> Un serveur **Model Context Protocol** réutilisable qui donne à n'importe quel assistant (Claude
> Desktop, Claude Code, un agent maison) un accès fiable à la météo mondiale : géocodage, prévisions,
> historique avec résumé calculé, qualité de l'air. Testé avec un vrai client MCP, empaqueté en Docker,
> et évalué de bout en bout avec le LLM local du projet 13.

**Stack :** Python · SDK MCP officiel 2.3 (`MCPServer`, stdio et Streamable HTTP) · httpx · Pydantic ·
API Open-Meteo (sans clé) · Docker · pytest

## Résultats

**Évaluation de bout en bout** : l'agent du projet 13 (Qwen3-4B en local) branché sur le serveur par le
vrai protocole (sous-processus stdio) répond à 23 questions météo **de test**, exécutées une seule fois.
Les vérités terrain viennent d'appels directs à l'API, avec un code indépendant du serveur.

| Type de question | Agent + serveur MCP | Même modèle sans outils |
|---|---|---|
| Valeur d'un jour (« température max à Nantes le 25 septembre ») | **6/6** | 0/6 |
| Agrégat sur une période (cumul de pluie, record, jour le plus chaud…) | **9/10** | 0/10 |
| Écart entre deux villes | 1/2 | 0/2 |
| Comparaison de deux villes | **2/2** | 0/2 |
| Géocodage (altitude, région, population) | **3/3** | 1/3 |
| **Total** | **21/23 = 91 %** [73 ; 98] | 1/23 = 4 % [1 ; 21] |
| Latence médiane par question (CPU) | 56 s | 19 s |

![Exactitude par type de question](reports/figures/exactitude_par_type.png)

- **McNemar apparié** : 20 questions gagnées par l'agent seul, 0 par le modèle sans outils (p < 0,0001).
  Sans outils, le modèle refuse (« données inaccessibles ») ou invente (0 mm de pluie, 1 400 m d'altitude
  pour Briançon au lieu de 1 301 m).
- **Homonymes résolus** : Valence (Drôme et non l'Espagne) et Saint-Pierre (La Réunion, code `RE`). Le
  modèle a passé le bon code pays après l'avertissement du serveur.
- **Appels MCP** : 30 appels, latence médiane 0,7 s. La queue va jusqu'à 26 s : lenteurs et quotas
  de l'API publique, pas le serveur.
- **Les 2 échecs** :
  - t18 : le modèle calcule Paris − Nice au lieu de Nice − Paris (2,3 au lieu de −2,3).
  - t16 : effet de bord d'une correction faite sur le dev. La liste des codes d'outre-mer ajoutée dans
    la description du paramètre `pays` a conduit le modèle à passer `pays="MT"` (Malte) pour Ajaccio.

**Tests du serveur** : 18 tests hors ligne, où un vrai client MCP parle au serveur en mémoire, avec un faux
Open-Meteo sous forme de transport httpx. S'y ajoutent 2 tests contre les vraies API (`-m network`). Le
conteneur Docker a été vérifié en Streamable HTTP : liste des outils, ressource, contrôle de santé, et un
vrai appel de géocodage.

## Démarche

1. **Client Open-Meteo indépendant de MCP** (`openmeteo.py`). La logique est testable sans protocole :
   - validation des arguments (coordonnées, dates, 16 jours de prévision, 366 jours d'historique,
     historique jusqu'à hier) ;
   - nouvelles tentatives sur erreur réseau ;
   - cache disque des réponses sur le passé, pour qu'un benchmark soit rejouable.
2. **Trois sources d'historique avec repli automatique.** ERA5 (depuis 1940), puis les prévisions
   archivées (depuis 2022), puis l'API de prévision (environ 92 derniers jours). Le jour des mesures, les
   quotas journaliers des deux premières étaient **épuisés pour l'adresse IP partagée de la machine** :
   le repli a servi en vrai. La source utilisée est toujours renvoyée avec les données.
3. **Le serveur** (`server.py`) : 4 outils, 1 ressource (`meteo://codes-wmo`), 1 prompt (`bulletin`).
   - Outils annotés en lecture seule et idempotents, schémas JSON générés depuis les types Pydantic,
     bornes vérifiées (`jours ≤ 16`, latitude…).
   - Erreurs en français, renvoyées au client (`ToolError`) au lieu de faire planter la session. Les
     dates sont validées **avant** tout appel réseau.
   - **Homonymes signalés** : « Brest » renvoie d'abord Brest… en Biélorussie (premier résultat du
     géocodeur). Le serveur ajoute un champ `attention` qui liste Brest (Bretagne, France) et invite à
     préciser `pays`.
4. **Pont MCP → agent** (`bridge.py`). Il lance le serveur en sous-processus, liste ses outils et les
   convertit en outils de l'agent du projet 13 (schéma repris tel quel). La session asynchrone vit sur un
   fil dédié. Chaque appel est chronométré.
5. **Protocole d'évaluation** :
   - **Pilote** (8 questions, traces dans `data/runs_pilote/`) : trois problèmes trouvés, voir plus bas.
   - **Dev** (23 questions) : v1 20/23, v2 21/23 (`reports/eval_dev_v1.json`, `eval_dev_v2.json`). La
     v3 n'a été vérifiée que sur la question qui l'a motivée (Saint-Denis de La Réunion).
   - **Test** : 23 nouvelles questions (mêmes gabarits, autres villes et dates), exécutées une fois. Une
     exécution touchée par un dépassement de quota de l'API n'est pas notée : elle est rejouée. 6
     questions l'ont été, et l'erreur de quota n'a jamais atteint la note.

**Ce que le pilote a appris** (avant toute mesure sur le test) :

| Problème observé | Correction |
|---|---|
| Pour un mois, le JSON indenté dépassait la troncature du client (3 000 caractères). Le **résumé, placé après les 31 jours, disparaissait** : le modèle additionnait les 5 jours visibles (21,1 mm au lieu de 101,3) | Résumé **avant** le détail, une ligne par jour : 31 jours tiennent en moins de 3 000 caractères (test de non-régression) |
| Le modèle croyait le 3 novembre 2026 dans le futur | Date du jour dans le prompt de l'agent |
| Quota de l'API dépassé en pleine évaluation | Exécution non enregistrée, rejouée ensuite |

Ce que le dev a appris :
- g02 et g03 : le modèle ne reliait pas « service de géocodage » à `chercher_lieu`. Le mot a été ajouté
  à la description de l'outil, avec une règle dans le prompt.
- c04 : la température maximale de Nice était comparée à la minimale de Strasbourg. Règle ajoutée :
  même grandeur pour chaque lieu.
- j06 : `pays="FR"` pour La Réunion. La description de `pays` mentionne désormais les codes d'outre-mer
  (v3).

## À retenir

- **Concevoir un outil pour un LLM, c'est concevoir sa sortie.** Le même serveur, avec le résumé placé
  avant ou après le détail, fait passer une question de juste à fausse. Ce n'est pas le modèle qui
  manquait d'intelligence : la troncature du client avait coupé l'information.
- **Chaque mot des descriptions d'outils est une consigne.** Ajouter « géocodage » a réglé deux
  questions ; ajouter une liste de codes pays en a cassé une autre (Malte pour Ajaccio). Il faut un jeu de
  test séparé pour voir ces effets de bord.
- **Une API publique gratuite n'est pas une dépendance fiable** derrière une IP partagée : quotas,
  latence jusqu'à 26 s. D'où les replis entre sources, le cache et une évaluation qui écarte ces
  incidents au lieu de les compter comme erreurs du modèle.
- **Signaler l'ambiguïté plutôt que la cacher** : le serveur ne devine pas quel Brest est le bon, il le
  dit, et le modèle corrige.
- MCP sépare proprement les rôles : le même serveur sert un agent local de 4 milliards de paramètres,
  Claude Desktop ou un conteneur HTTP, sans une ligne de code spécifique.

## Lancer le projet

```bash
make install           # pip install -e ../13-tool-agent -e ".[dev]"
make test              # 18 tests hors ligne (vrai client MCP, faux Open-Meteo)
make test-network      # 2 tests contre les vraies API
meteo-mcp              # serveur stdio
meteo-mcp --http       # Streamable HTTP sur http://127.0.0.1:8000/mcp
make docker && docker run -p 8000:8000 meteo-mcp
```

Dans Claude Desktop ou tout client MCP, voir `examples/claude_desktop_config.json`. Pour l'évaluation
de bout en bout (serveur LLM local du projet 13 requis) :

```bash
make benchmark         # vérités terrain par appels directs à l'API
python -m meteo_mcp.evaluate --set test
make report            # rapport et figure depuis les exécutions en cache, sans LLM
```

Variables : `METEO_SOURCE_HISTORIQUE` (`auto`, `archive`, `historical-forecast`, `recent`),
`METEO_CACHE_DIR`, `METEO_LOG_LEVEL`.

## Structure

```
src/meteo_mcp/
  openmeteo.py     client de l'API : validation, replis entre sources, cache, résumé calculé
  server.py        serveur MCP : outils, ressource, prompt, transports stdio et HTTP
  wmo.py           codes météo WMO en français
  bridge.py        pont MCP → outils de l'agent du projet 13
  benchmark.py     questions (dev et test) et vérités terrain par appels directs
  evaluate.py      agent + MCP vs sans outils, McNemar, figure
tests/             protocole (client MCP en mémoire), client Open-Meteo, réseau (optionnel)
data/              dev.jsonl, benchmark.jsonl, caches des réponses de l'API, traces (pilote, dev, test)
examples/          configuration Claude Desktop
Dockerfile         image de 239 Mo, utilisateur non root, contrôle de santé
```

## Limites et pistes

- **23 questions de test** : l'IC à 95 % va de 73 à 98 %. Pour comparer deux versions des descriptions
  d'outils, il faudrait des centaines de questions et plusieurs exécutions.
- Benchmark limité à la France (plus deux territoires d'outre-mer) et à septembre-novembre 2026 (seule
  source disponible ce jour-là). Les vérités terrain sont celles du modèle météo d'Open-Meteo, pas de
  stations de mesure.
- La question g02 (région de Mende) reste ratée sur le dev. Le modèle répond « Languedoc-Roussillon »
  de mémoire, sans appeler d'outil : une ancienne région, fusionnée en 2016.
- Pistes :
  - accepter `pays="FR"` pour l'outre-mer côté serveur, au lieu de compter sur la description ;
  - faire calculer les écarts par un outil (`comparer`) plutôt que par le modèle ;
  - authentification et limitation de débit pour un déploiement HTTP public ;
  - publication sur un registre MCP.
