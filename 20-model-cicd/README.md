# 20 · CI/CD d'un modèle : contrat de données, porte de promotion et déploiement

> Le modèle de durée de course du projet 19 doit être réentraîné chaque mois, quand la TLC publie de
> nouvelles courses. Ce projet en fait un pipeline GitHub Actions : contrat sur les données brutes,
> entraînement, **porte de promotion** contre le modèle en production, image Docker, test de fumée,
> puis déplacement de l'alias `champion` dans le registre MLflow. Le pipeline a lui-même été évalué
> sur 15 candidats et 15 livraisons de données. Il laisse passer les **11 candidats sains** et les
> **11 vrais mois**, et bloque les **4 modèles fautifs** et les **4 livraisons corrompues**. Il a fallu
> pour cela corriger la porte et le contrat. Les deux corrections sont documentées ci-dessous et
> validées sur des cas jamais vus.

**Stack :** GitHub Actions (exécuté localement avec act) · MLflow 3 (registre, alias, models from code) ·
LightGBM · FastAPI · Docker (BuildKit, secrets de build) · pytest · ruff · NYC TLC Trip Records

![Verdict de la porte pour chaque candidat](reports/figures/porte_candidats.png)

*Chaque candidat est jugé contre le même champion sur avril 2024, un mois qu'aucun modèle n'a vu.
Les cinq dernières graines saines ont été entraînées après la correction de la porte, pour la tester.*

## Résultats

### Le pipeline

```
qualité ──► modèle ───────────────────────────────────────► image ─────────────────► promotion
ruff        contrat de données → entraînement → porte        build → démarrage        alias champion
pytest      (chaque mois brut)   (candidat)     (vs champion) → test de fumée HTTP    (si porte ok,
19 et 20                                                                               hors pull request)
```

| Étape | Ce qu'elle vérifie | Bloque si |
|---|---|---|
| Contrat de données | schéma et types, volume, durées valides, zones connues, dates dans le mois, PSI de la durée, de l'heure et des zones | un seul contrôle échoue |
| Porte : performance | MAE contre le champion, **non-infériorité** sur bootstrap apparié par jour | borne haute de l'IC > +0,05 min |
| Porte : référence | MAE contre la médiane par trajet et tranche horaire (sans apprentissage) | borne haute de l'IC ≥ 0 |
| Porte : tranches | MAE par arrondissement de départ (≥ 5 000 courses) | une tranche se dégrade de plus de 10 % |
| Porte : comportement | heure de pointe plus lente que la nuit, durée croissante avec la distance, invariance au nombre de passagers | plancher du domaine franchi, ou recul par rapport au champion |
| Porte : schéma, bornes, latence | passagers facultatifs, zone 264 refusée, prédictions entre 1 et 120 min, p95 d'une requête | un seul échec |
| Image | `/health`, deux prédictions plausibles, zone 999 refusée (422), p95 HTTP | un seul échec |

Tous les seuils sont dans `config.py`, écrits avant la première exécution. Chaque étape écrit un
rapport JSON et Markdown dans `ci_out/`, recopié dans le résumé du run GitHub Actions.

### Évaluation du pipeline

Un pipeline de CI qui ne bloque jamais rien, ou qui bloque tout, ne protège pas la production. Avant
tout entraînement, j'ai fixé une liste de scénarios avec le verdict attendu
(`scripts/scenarios.py`), puis je les ai exécutés sur les vraies données.

**Contrat de données** : quatre défauts de livraison réalistes, fabriqués à partir d'avril 2024.

| Livraison | Contrat v1 | Contrat v2 | Contrôle qui bloque |
|---|---|---|---|
| 30 % des heures d'arrivée égales à l'heure de départ | bloquée | bloquée | part des durées valides : 0,69 (seuil 0,95) |
| colonne `PULocationID` renommée en minuscules | bloquée | bloquée | schéma |
| livraison partielle (10 premiers jours) | bloquée | bloquée | volume relatif : 0,41 (seuil 0,6) |
| identifiants de zones décalés d'un cran | **acceptée** | bloquée | PSI des zones : 5,6 au départ, 4,2 à l'arrivée (seuil 0,25) |
| vrais mois de 2024 | 4 conformes sur 4 (janvier à avril) | **11 conformes sur 11** (février à décembre) | PSI des zones au plus 0,033 |

Le décalage des zones passait la v1 : tous les identifiants restent entre 1 et 263, et les durées ne
changent pas. Seule la répartition des courses entre zones trahit le défaut. Le contrat v2 y ajoute
un PSI, avec le seuil de 0,25 déjà utilisé pour la durée et l'heure. Je l'ai vérifié ensuite sur huit
mois réels qu'il n'avait jamais vus (mai à décembre 2024) : aucune fausse alerte.

**Porte de promotion** : le champion est appris sur janvier et février (1,5 million de courses, graine 0,
123 s). Chaque candidat est jugé sur 500 000 courses d'avril.

| Candidat | MAE (min) | Écart au champion [IC 95 %] | Porte v1 | Porte v2 | Contrôles en échec (v2) |
|---|---|---|---|---|---|
| Champion | 3,617 | — | | | |
| Réentraînement mensuel (février-mars) | 3,603 | −0,014 [−0,055 ; +0,022] | refusé | **accepté** | — |
| Graines 1 à 5 (janvier-février) | 3,609 à 3,616 | borne haute ≤ +0,005 | refusés | **acceptés** | — |
| Graines 6 à 10, **nouvelles** | 3,613 à 3,617 | borne haute ≤ +0,005 | — | **acceptés** | — |
| Faute : horodatage décalé de 5 h | 5,058 | +1,44 [+1,28 ; +1,60] | refusé | refusé | performance, arrondissements, référence, heure de pointe, passagers |
| Faute : sans variables géométriques | 3,646 | +0,029 [−0,019 ; +0,068] | refusé | refusé | non-infériorité, Brooklyn +11,6 %, distance, passagers |
| Faute : 60 arbres au lieu de 1 095 | 4,843 | +1,23 [+1,08 ; +1,36] | refusé | refusé | performance, arrondissements, référence |
| Faute : identifiants de zones décalés | 13,881 | +10,26 [+9,84 ; +10,65] | refusé | refusé | performance, arrondissements, référence, distance, passagers |

**La v1 bloquait tous les candidats sains.** Le seul contrôle en cause était l'invariance au nombre de
passagers : passer de 1 à 2 passagers devait changer la durée de moins d'une minute sur 99 % des 300
trajets testés. Les 11 candidats sains atteignent 96,7 % à 98,7 %, et **le champion en production
n'atteint que 96,3 %** : le seuil était mal calibré, pas les modèles.

![Contrôle passagers, v1 contre v2](reports/figures/porte_v1_v2_passagers.png)

Baisser le seuil à 0,96 aurait fait passer les candidats observés. Mais ce serait ajuster la règle au
résultat. La correction suit un autre principe : rien dans le métier n'impose cette invariance (le
nombre de passagers corrèle avec le motif du trajet). La v2 garde des **planchers absolus uniquement
pour les lois du domaine** : la pointe plus lente que la nuit (≥ 0,95) et la durée croissante avec la
distance (Spearman ≥ 0,80). Pour le reste, elle demande seulement de **ne pas reculer par rapport au
champion** (tolérances de 0,02 ou 0,05). Les dix candidats initiaux ont été rejugés, puis cinq graines
jamais vues ont été entraînées : toutes acceptées.

**Ce que montrent les fautes**
- **La moyenne cache une faute ciblée.** Sans les variables géométriques, la MAE globale ne bouge que
  de 0,03 min (2 secondes). La non-infériorité la rejette de justesse (borne haute +0,068 pour une marge
  de 0,05). Deux autres contrôles l'attrapent nettement. À Brooklyn, la MAE passe de 7,27 à 8,11 min
  sur 6 333 courses (+11,6 %), alors que Manhattan ne bouge pas (+0,4 %). Et la corrélation entre la
  distance et la durée tombe de 0,879 à 0,812.
- **Les tests de comportement ne remplacent pas la performance.** Le modèle à 60 arbres passe tous les
  tests de comportement (Spearman 0,945, mieux que le champion). Pourtant il se trompe de 1,2 min de
  plus en moyenne. À l'inverse, l'horodatage décalé de 5 h se voit immédiatement au comportement : le
  modèle juge la nuit plus lente que l'heure de pointe pour 99 % des trajets.
- **Défense en profondeur.** Le décalage des zones passait le contrat v1, mais la porte l'arrêtait
  (MAE 13,9 min). Le contrat v2 l'arrête désormais avant l'entraînement, sans dépenser de calcul.

### Le workflow GitHub Actions, exécuté localement

Le fichier `.github/workflows/model-cicd.yml` a été exécuté de bout en bout avec act (événement
`workflow_dispatch`, valeurs par défaut). **Les quatre jobs passent en 11 min 39 s** sur 4 cœurs CPU.

| Job | Étapes clés (durée) | Résultat |
|---|---|---|
| Qualité du code | installation (55 s), ruff, tests des projets 19 et 20 (10 + 15 tests, 34 s) | ✅ |
| Données, entraînement, porte | contrat sur 3 mois (10 s), champion (1 min 38), candidat février-mars (1 min 35), porte (2 min 36), export | ✅ porte franchie : 10 contrôles sur 10 |
| Image Docker et test de fumée | build (3 s, couches de dépendances déjà en cache), démarrage jusqu'à `healthy` (6 s), test de fumée (3 s) | ✅ |
| Promotion du candidat | téléchargement du registre, déplacement de l'alias (3 s) | ✅ version 2 → `champion`, version 1 → `ancien-champion` |

Le candidat du workflow obtient exactement les chiffres du scénario « réentraînement mensuel » : MAE
3,603 contre 3,617, IC [−0,055 ; +0,022]. L'entraînement et la porte sont déterministes (graines,
échantillons fixes). Le test de fumée interroge le conteneur en HTTP : 56,1 min pour JFK → Midtown un
mardi à 17 h 30, 32,3 min à 4 h, zone 999 refusée avec un code 422, p95 de 18 ms sur 50 requêtes.
L'image pèse 1,03 Go.

Même workflow avec la faute « fuseau horaire » choisie dans le formulaire (`--input
faute=fuseau-horaire`) : **le pipeline devient rouge en 9 min 08 s**. La porte refuse le candidat
(MAE 5,058, cinq contrôles en échec, résumé affiché dans le run). Les jobs image et promotion ne
démarrent pas, et le champion reste en place. Les étapes des deux exécutions sont dans
`reports/act_vert.log` et `reports/act_faute.log`.

L'exécution avec act a trouvé deux défauts que les tests locaux ne voyaient pas :
- les tests écrivaient leurs rapports dans le résumé du run GitHub Actions (`GITHUB_STEP_SUMMARY`) ;
- l'image du runner n'avait pas `docker buildx`, que BuildKit exige.

Les deux sont corrigés.

## Démarche

1. **Un registre, des alias, aucun chemin en dur.** Le service ne connaît que
   `models:/duree-course-taxi-ci@champion`. Les alias forment le cycle de vie :
   - `candidat` : le dernier entraînement ;
   - `champion` : la version en production ;
   - `ancien-champion` : la version précédente, pour revenir en arrière avec
     `python -m model_ci alias --nom champion --version N`.

   Chaque version porte en tags ses mois d'entraînement, sa faute éventuelle et sa date de promotion.
   La graine et la taille de l'échantillon sont dans les paramètres du run MLflow.
2. **Models from code plutôt que pickle.** Le modèle MLflow est enregistré depuis un fichier source
   (`pyfunc_entry.py`) avec le code du paquet du projet 19. Il n'y a pas d'objet Python sérialisé à
   faire confiance au chargement. Le projet 19 utilisait cloudpickle et l'avait signalé comme limite.
3. **Non-infériorité plutôt que supériorité.** Un réentraînement mensuel apporte surtout des données
   fraîches. Il ne bat presque jamais le champion de façon significative (−0,014 min, IC [−0,055 ;
   +0,022]). Exiger la supériorité bloquerait toutes les mises à jour. La porte exige qu'il ne soit pas
   pire de plus de 0,05 min, avec un intervalle calculé en rééchantillonnant des jours entiers (les
   courses d'un même jour partagent la météo et le trafic).
4. **La porte compare au champion, sur un mois que personne n'a vu.** Avril 2024 n'a servi à entraîner
   ni le champion ni les candidats. La référence sans apprentissage est réapprise sur les mêmes mois que
   le candidat, pour une comparaison à armes égales.
5. **Des fautes réalistes, injectées à l'entraînement.** Une erreur de fuseau horaire dans un ETL, une
   variable oubliée dans un refactoring, un hyperparamètre écrasé, une table de correspondance décalée.
   Elles sont sélectionnables dans le workflow (`workflow_dispatch`, champ `faute`), pour montrer le
   blocage en direct.
6. **Une image qui ne contient que le service.** L'image installe `mlflow-skinny` et les versions
   exactes qui ont produit le modèle, copie le modèle exporté et `serve.py`, et tourne sous un
   utilisateur non root, avec un `HEALTHCHECK`. Derrière un proxy d'entreprise, le certificat passe en
   secret de build BuildKit : il n'apparaît dans aucune couche de l'image (vérifié dans
   `docker history`).
7. **Le workflow testé en vrai.** Le fichier `.github/workflows/model-cicd.yml` a été exécuté de bout en
   bout avec [act](https://github.com/nektos/act), qui rejoue GitHub Actions dans Docker. Aucun dépôt
   GitHub n'était disponible pour ce portfolio.

## À retenir

- **Il faut tester la porte elle-même.** Mes seuils semblaient raisonnables sur le papier. Sans les
  scénarios, la v1 serait partie en production et aurait bloqué tous les réentraînements. L'équipe
  aurait vite appris à la contourner. Mesurer les faux positifs et les faux négatifs d'une porte est
  aussi important que mesurer ceux du modèle.
- **Corriger une règle sur ses propres échecs demande une validation hors échantillon.** La porte v2
  et le contrat v2 ont été conçus en regardant les erreurs de la v1. Je ne les ai jugés crédibles
  qu'après des cas jamais vus : cinq graines nouvelles pour la porte, huit mois réels pour le contrat.
- **La performance globale suffisait ici, mais de justesse.** La non-infériorité refuse les 4 fautes,
  dont la faute géométrique avec 0,018 min de marge seulement. Les tranches et le comportement l'auraient
  arrêtée même avec un intervalle un peu plus favorable. Chaque faute a échoué à au moins trois
  contrôles : cette redondance est voulue.
- **La porte coûte le prix d'un entraînement.** Environ 100 s pour entraîner un candidat et 2,5 à 3 min
  pour la porte sur 4 cœurs CPU. Sans l'échantillon de 500 000 courses, la prédiction sur les
  3,5 millions de courses d'avril dominait le temps de la porte.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate
make install                 # paquets des projets 19 et 20 (avec les outils de test)
bash ../19-experiment-tracking/scripts/get_data.sh 2024-01 2024-02 2024-03 2024-04
make lint test               # ruff, puis 15 tests sur une ville miniature synthétique (environ 25 s)
make ci                      # tout le pipeline, comme la CI : contrat, champion, candidat, porte, image, fumée, promotion
make scenarios figures       # évaluation du pipeline (environ 2 h 30 sur 4 cœurs CPU)
docker build -f ci/act-runner.Dockerfile -t act-runner-py313:local ci/
make act                     # le vrai workflow GitHub Actions, en local (act et Docker requis)
```

Démontrer un blocage, ou revenir en arrière :

```bash
python -m model_ci train --mois 2024-02,2024-03 --faute fuseau-horaire
python -m model_ci gate --mois 2024-04          # code de sortie 1, rapport dans ci_out/porte.md
python -m model_ci alias --nom champion --version 1
```

## Structure

```
src/model_ci/
  config.py        fenêtres de mois, hyperparamètres (issus du projet 19), seuils du contrat et de la porte
  datacheck.py     contrat de données d'un mois brut (schéma, volumes, parts, PSI)
  training.py      entraînement d'un candidat, fautes injectables, enregistrement au registre, alias
  pyfunc_entry.py  point d'entrée « models from code » du modèle MLflow
  gate.py          porte de promotion : non-infériorité, référence, tranches, comportement, schéma, latence
  serve.py         API FastAPI autonome (copiée seule dans l'image)
  report.py        rapports JSON et Markdown, résumé GitHub Actions
  cli.py           validate-data, bootstrap, train, gate, promote, alias, export, smoke
serving/           Dockerfile et dépendances figées de l'image de service
ci/                image du runner pour act (Python 3.13, Node, client Docker)
scripts/           scenarios.py (évaluation du pipeline), figures.py
reports/           scenarios_porte_v1.json, scenarios.json (porte v2), contrat_donnees_v2.json,
                   act_vert.log et act_faute.log (étapes des deux exécutions du workflow), figures/
tests/             ville miniature : contrat, règles de la porte, pipeline complet (promotion, refus d'une
                   faute, candidat modifié après la porte, retour arrière), API et test de fumée
../.github/workflows/model-cicd.yml   le workflow
```

## Limites et pistes

- **Registre local à chaque run.** Sans serveur MLflow, le workflow recrée un registre SQLite et un
  champion à chaque exécution, puis le transmet entre les jobs sous forme d'artefact. C'est une
  démonstration. En équipe, le secret `MLFLOW_TRACKING_URI` pointerait vers un serveur partagé et le
  champion serait réellement celui du mois précédent. Le workflow le prend déjà en charge.
- **Validation hors échantillon partielle.** Les nouvelles graines testent les faux positifs de la v2,
  pas ses faux négatifs. Le contrôle des passagers est désormais plus permissif. Aucune faute ne
  reposait sur lui seul, mais une faute qui ne toucherait que ce comportement passerait plus facilement.
- **Contrôle par tranche sans intervalle de confiance.** La dégradation de 10 % par arrondissement est
  une valeur ponctuelle. Pour des tranches plus petites, il faudrait le même bootstrap par jour que pour
  la MAE globale.
- **Un seul mois de porte.** Chaque verdict repose sur avril 2024 (30 jours). Une porte sur deux mois,
  ou une évaluation en ombre en production avant la promotion, réduirait l'incertitude.
- **Image de 1 Go.** LightGBM, pandas, pyarrow et MLflow pèsent lourd. Exporter le booster seul en ONNX
  ou en texte LightGBM, sans MLflow à l'exécution, diviserait la taille. Le projet 22 mesure ce genre
  d'optimisation.
- **Pas de déploiement réel.** Le job de promotion déplace un alias. Un vrai déploiement pousserait
  l'image vers un registre de conteneurs, puis la mettrait en service progressivement (canari), avec un
  monitoring qui peut déclencher le retour arrière. C'est l'objet des projets 21 et 24.
