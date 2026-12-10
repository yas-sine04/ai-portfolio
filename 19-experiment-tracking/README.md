# 19 · Suivi d'expériences avec MLflow : durée des courses de taxi à New York

> Un service de VTC doit annoncer la durée d'une course au moment de la commande, avant que le
> chauffeur ne parte. On l'estime à partir de plus de 9,3 millions de courses réelles de taxis new-yorkais.
> Toutes les expériences sont tracées dans MLflow : références, ablations et 40 essais Optuna, soit
> 54 runs. Le meilleur modèle est enregistré dans le registre sous l'alias `champion`. Sur un mois de
> test jamais vu, il se trompe de **3,4 minutes en moyenne, 15 % de moins** que la médiane historique
> par trajet et tranche horaire.

**Stack :** Python · MLflow 3 (suivi, jeux de données, registre, modèle pyfunc) · Optuna (TPE) · LightGBM ·
scikit-learn · pandas · pyshp + Shapely · NYC TLC Trip Records · pytest

![Les 54 runs dans l'interface MLflow](reports/figures/mlflow_runs.png)

*L'expérience dans l'interface MLflow. Chaque run porte ses jeux de données (avec leur empreinte), son
commit git, ses paramètres et ses métriques. Le run `champion` est relié à la version 1 du modèle enregistré.*

## Résultats

**Données.** [Courses des taxis jaunes](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
publiées par la Taxi & Limousine Commission de New York, et carte officielle des 263 zones de taxi.

| Mois | Rôle | Courses brutes | Courses gardées |
|---|---|---|---|
| Janvier 2024 | entraînement | 2 964 624 | 2 898 428 |
| Février 2024 | validation : tous les choix | 3 007 526 | 2 944 854 |
| Mars 2024 | test : lu une seule fois | 3 582 628 | 3 506 595 |

Exclusions, comptées une par une dans `reports/metrics_*.json` : zone inconnue ou hors de New York
(environ 1 %), durée hors de 1 à 120 minutes (environ 1,1 %), prise en charge datée hors du mois (une
vingtaine de courses).

**Test (mars 2024, 3,5 millions de courses).** Le modèle est réentraîné sur janvier et février avec la
configuration choisie sur février, puis évalué une seule fois.

| Modèle | MAE (min) [IC 95 %] | RMSE (min) | Erreur médiane (min) | R² |
|---|---|---|---|---|
| Médiane globale | 8,39 [8,17 ; 8,62] | 13,28 | 5,45 | −0,11 |
| Médiane par paire de zones et tranche horaire (référence) | 4,05 [3,92 ; 4,22] | 7,03 | 2,49 | 0,69 |
| **Champion : LightGBM réglé** | **3,43** [3,34 ; 3,56] | **5,48** | **2,31** | **0,81** |

- **Gain sur la référence : −0,62 min** de MAE, IC 95 % [−0,67 ; −0,56], apparié sur les mêmes courses.
  Aucun des 2 000 rééchantillonnages n'inverse le signe.
- **Les intervalles sont calculés par bootstrap de jours, pas de courses.** Les courses d'un même jour
  partagent la météo, le trafic et les événements. Rééchantillonner 3,5 millions de courses comme si
  elles étaient indépendantes donnerait des intervalles bien trop étroits.

![Erreur selon l'heure sur le test](reports/figures/erreur_par_heure_test.png)

Le modèle gagne partout, et surtout là où la référence est grossière. À 6 h, sa tranche « matin »
(6 h à 10 h) mélange l'aube et l'heure de pointe. Vers 15 h, sa tranche « journée » (10 h à 16 h)
ignore la montée du trafic de fin d'après-midi. LightGBM utilise la minute de la journée et n'a pas
ce problème.

**Validation (février 2024) : toutes les expériences.**

![Comparaison sur la validation](reports/figures/comparaison_validation.png)

| Run MLflow | MAE val (min) [IC 95 %] | Ce qu'il montre |
|---|---|---|
| `reference-mediane-globale` | 7,89 [7,63 ; 8,14] | plancher : une seule valeur pour toutes les courses |
| `reference-mediane-paire` | 4,29 [4,10 ; 4,49] | une table de médianes par trajet fait déjà la moitié du travail |
| `reference-mediane-paire-tranche` | 3,91 [3,76 ; 4,07] | **référence sérieuse** : trajet × tranche horaire × semaine ou week-end |
| `ridge-log` | 5,05 [4,91 ; 5,20] | un modèle linéaire fait moins bien que la table de médianes |
| `lgbm-defaut` | 3,52 [3,41 ; 3,64] | LightGBM, réglages par défaut, 100 arbres |
| **`lgbm-optuna`** | **3,32** [3,19 ; 3,45] | **choisi** : −0,20 min [−0,23 ; −0,18] contre le défaut, −0,60 min [−0,65 ; −0,53] contre la référence |
| `lgbm-defaut-FUITE-distance-mesuree` | 2,95 [2,85 ; 3,06] | **exclu** : utilise la distance parcourue, connue seulement à l'arrivée |

**Ablations** : chaque groupe de variables est retiré du LightGBM par défaut, un run MLflow par groupe.

![Ablations](reports/figures/ablations.png)

**Recherche d'hyperparamètres.** 40 essais Optuna avec l'échantillonneur TPE (graine 0). Chaque essai
est un run MLflow enfant du run `optuna-lgbm`. Les essais apprennent sur 1 million de courses de janvier
et s'arrêtent tôt sur 500 000 courses de février.

![Historique Optuna](reports/figures/optuna_historique.png)

## Démarche

1. **Uniquement ce qu'on sait à la commande.** Zones de départ et d'arrivée, date et heure, nombre de
   passagers. La distance parcourue (`trip_distance`) n'est mesurée qu'à l'arrivée : elle n'entre pas
   dans le modèle. À sa place, je calcule la géométrie depuis la carte officielle des zones :
   centroïdes, distance et décalages entre centroïdes, taille des zones, aéroports. Le run marqué
   `FUITE` montre ce que la vraie distance ferait gagner (2,95 au lieu de 3,52 min). C'est exactement le
   genre de score trop beau qu'on publie par erreur.
2. **Découpage temporel.** On apprend sur janvier, on choisit sur février, on teste sur mars. C'est
   la situation réelle : le modèle sert toujours sur des courses futures. Un découpage aléatoire mêlerait
   les jours et masquerait la dérive d'un mois à l'autre.
3. **Des références qu'un métier utiliserait.** La médiane historique par trajet et tranche horaire,
   avec des replis quand une case a moins de 20 courses, n'a besoin d'aucun apprentissage. C'est elle
   qu'il faut battre, pas une moyenne globale.
4. **Tout passe par MLflow.** Pour chaque run :
   - paramètres, métriques et intervalles de confiance ;
   - jeux de données avec source (URL TLC), schéma et empreinte (`mlflow.data`) ;
   - commit git et indicateur « code modifié » ;
   - artefacts : importance des variables, historique Optuna.
   Les figures de ce README sont construites en interrogeant MLflow (`mlflow.search_runs`,
   `download_artifacts`), pas recopiées à la main.
5. **Règle de choix fixée d'avance** : la plus petite MAE de validation, hors ablations et hors fuite.
   Elle est écrite dans le code et le résultat est dans `reports/selection.json`.
6. **Deux étapes séparées.** `train dev` fait tous les essais. `train test` réentraîne la configuration
   choisie sur janvier et février, avec le nombre d'arbres trouvé par arrêt anticipé, lit mars et
   enregistre le modèle. `train test` refuse de tourner une deuxième fois : le test ne sert pas à choisir.
7. **Un modèle enregistré autonome.** Le modèle pyfunc embarque le booster LightGBM, la table des
   zones et le code du paquet (`code_paths`).
   - Il prend en entrée la commande brute (`pickup_datetime`, `PULocationID`, `DOLocationID`,
     `passenger_count` facultatif) et rend des minutes.
   - Sa signature est déclarée explicitement : identifiants en entiers 64 bits, passagers facultatifs.
   - Un service le charge par `models:/duree-course-taxi@champion` sans connaître les variables.
     Changer de modèle revient à déplacer l'alias.

## À retenir

- **La moitié du chemin se fait sans apprentissage.** Passer de la médiane globale à la médiane par
  trajet et tranche horaire divise l'erreur par deux (7,89 → 3,91 min). LightGBM retire ensuite 15 %
  de plus. Une table de médianes se met en production en une heure. Ces 15 % ne valent l'effort que si
  le métier en a besoin.
- **Le réglage, c'est surtout le choix de la perte.** Optuna a vite convergé vers une perte quadratique
  sur log(durée) (34 essais sur 40). Le premier essai était déjà à 0,01 min du meilleur. Les 39
  suivants n'ont gagné que 0,009 min sur l'échantillon de validation. Au-delà de 10 essais, la recherche
  n'apportait presque plus rien.
- **L'importance par gain ne dit pas ce qu'une variable apporte.** La géométrie pèse 76 % du gain des
  arbres, la date et l'heure 8 %. Pourtant, retirer la date et l'heure coûte plus que retirer la
  géométrie (+0,57 contre +0,49 min). Les identifiants de zone remplacent en partie la géométrie
  absente, mais rien ne remplace l'heure. Seule l'ablation mesure ce qu'une variable apporte en propre.
- **Le registre sépare le « quoi » du « comment ».** Le code qui sert le modèle ne connaît que l'alias
  `champion`. Réentraîner, comparer puis promouvoir une nouvelle version ne touche pas au service. C'est
  le point de départ de la CI/CD et du monitoring des projets suivants.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate
make install
make data          # courses TLC de janvier à mars 2024 (160 Mo) et carte des zones
make dev           # tous les runs de validation (environ 70 min sur 4 cœurs CPU)
make test-final    # réentraînement, test sur mars lu une fois, enregistrement (environ 25 min)
make figures
make ui            # interface MLflow sur http://127.0.0.1:5000
make predict       # exemple avec le modèle champion du registre
make test          # 10 tests sur une ville miniature synthétique, en quelques secondes
```

Exemple réel, avec des courses de mars que le modèle n'a jamais vues :

```
$ python -m taxi_eta.predict --depart 132 --arrivee 161 --heure "2024-03-12 17:30"
JFK Airport (Queens) → Midtown Center (Manhattan), 2024-03-12 17:30 : environ 59 min (modèle duree-course-taxi@champion)
```

Les 175 courses réelles de ce trajet en semaine entre 17 h et 18 h, en mars, ont duré 58 min en
médiane (51 à 63 min pour la moitié centrale). À 4 h du matin, le modèle annonce 31 min ; les deux
seules courses réelles de ce trajet à cette heure en mars ont duré 29 et 36 min.

## Structure

```
src/taxi_eta/
  config.py      chemins, mois, URI de suivi MLflow, jours fériés
  data.py        chargement et nettoyage (motifs d'exclusion comptés), géométrie des zones (shapefile)
  features.py    variables connues à la commande, groupes pour les ablations
  baselines.py   médiane globale, médiane par paire et par tranche horaire avec replis
  models.py      ridge sur log(durée), LightGBM (pertes, arrêt anticipé en minutes)
  evaluate.py    métriques, bootstrap de jours, comparaison appariée
  tracking.py    expérience MLflow, contexte git, traçage des jeux de données
  serving.py     modèle pyfunc autonome (commande brute → minutes)
  train.py       étapes dev et test, recherche Optuna, choix, enregistrement au registre
  predict.py     prédiction depuis models:/duree-course-taxi@champion
  figures.py     figures construites depuis les runs MLflow
scripts/get_data.sh  téléchargement des données TLC et de la carte des zones
reports/         metrics_dev.json, metrics_test.json, selection.json, runs_mlflow.csv, logs, figures/
tests/           ville miniature (vrai shapefile, 3 mois simulés) : nettoyage, géométrie, références,
                 bootstrap, chaîne complète dev → test → registre → chargement par alias
```

La base MLflow (`mlflow.db`) et les artefacts (`mlartifacts/`, 41 Mo) ne sont pas versionnés.
`make dev test-final` les reconstruit. `reports/runs_mlflow.csv` garde les 54 runs (paramètres et
métriques) lisibles sans MLflow.

## Limites et pistes

- **Biais négatif.** Le champion sous-estime la durée de 0,74 min en moyenne. C'est attendu : une perte
  sur log(durée) vise une valeur centrale proche de la médiane, et la médiane minimise la MAE. Pour un
  client, une course plus longue qu'annoncé est pire que l'inverse. Un service réel viserait plutôt un
  quantile (par exemple 60 %), ou corrigerait la prédiction après coup.
- **Trois mois d'hiver.** Le printemps, l'été et les grands événements ne sont pas couverts. Le projet 21
  rejoue les mois suivants, dont l'entrée en vigueur du péage urbain de Manhattan en janvier 2025, pour
  mesurer la dérive.
- **Pas de trafic en temps réel ni de météo.** Ce sont les deux informations qui manquent le plus à
  une estimation d'heure d'arrivée. Elles demanderaient des sources externes, disponibles au moment de
  la commande.
- **Janvier et février contre janvier seul.** Sur le même test, le modèle appris sur janvier seul fait
  3,52 min [3,41 ; 3,68], contre 3,43 pour le champion. Ce résultat est indicatif : l'écart n'a pas été
  testé de façon appariée, et le réentraînement sur janvier et février était décidé d'avance.
- **Sérialisation par cloudpickle.** MLflow sérialise l'objet Python du modèle et le signale par un
  avertissement. La variante « models from code » de MLflow, qui charge le modèle depuis un fichier
  source, évite le pickle. Je l'utiliserai dans le projet phare.
- **Suivi local.** La base SQLite et les artefacts sur disque suffisent pour une personne. Une équipe
  utiliserait un serveur MLflow partagé avec PostgreSQL et un stockage objet (S3 ou équivalent) : il
  suffit de changer `MLFLOW_TRACKING_URI`.
