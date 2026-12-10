# 24 · Plateforme ML de bout en bout

> Une plateforme MLOps complète qui tourne sur une seule machine : lac de données S3, registre de modèles,
> service à rechargement à chaud, surveillance et alertes, et une boucle de réentraînement qui se déclenche
> seule. En démonstration, sur de vraies courses de taxi new-yorkaises, l'alerte de performance a lancé deux
> réentraînements sans intervention. La porte de promotion a **promu** le premier (−1,18 min de MAE sur les
> courses réellement servies) et **refusé** le second, plus précis mais moins plausible. Le service a répondu à
> 115 200 prédictions sans une erreur, changement de version compris.

**Stack :** Docker Compose (9 services) · Garage (stockage objet compatible S3) · MLflow 3 (PostgreSQL +
artefacts S3) · FastAPI · LightGBM · Prometheus · Alertmanager · Grafana · boto3 · pytest

Projet phare de la semaine 4 : il assemble les briques des projets 19 (suivi d'expériences, modèle de durée de
course), 20 (contrat de données, porte de promotion) et 21 (métriques de surveillance, seuil d'alerte) en une
plateforme qui fonctionne seule.

## Résultats

**Une démonstration de 48 minutes, sans intervention.** Un client rejoue de vraies courses de taxi à 40
requêtes par seconde : 5 minutes d'une semaine de mars 2024, 18 minutes de la semaine du 9 décembre 2024, puis
25 minutes de celle du 8 décembre 2025. Chaque durée réelle revient 5 secondes après la prédiction. Tout le
reste est automatique : alerte, réentraînement, porte, promotion et rechargement.

![Chronologie de la démonstration](reports/figures/chronologie.png)

| Minute | Événement |
|---|---|
| 0 | v1 en service : appris sur janvier-février 2024, MAE de 3,42 min sur la semaine du 4 mars (référence sans apprentissage : 4,34) |
| 5,0 | bascule vers décembre 2024 : la MAE glissante passe d'environ 3,6 à 5,5 min |
| 5,5 | alerte `TaxiPerformanceDegradee` en attente, 28 s après la bascule |
| 15,5 | alerte déclenchée ; le contrôleur lance le pipeline 7 s plus tard |
| 21,3 | porte : **v2 promue** |
| 21,6 | le service charge v2, 18 s après la promotion, sans erreur ; la MAE glissante tombe vers 4,3 min |
| 23,1 | bascule vers décembre 2025 : l'alerte reste active |
| 35,6 | Alertmanager renvoie l'alerte (toutes les 20 min) ; le délai de carence est écoulé, nouveau pipeline |
| 40,6 | porte : **v3 refusée** ; v2 reste en service |

**Les deux décisions de la porte.** Elle juge le candidat sur les courses que le champion a réellement servies
pendant les 7 derniers jours. Le candidat est entraîné sur les 8 semaines qui précèdent. Intervalles à 95 % par
bootstrap apparié sur les heures.

| | Exécution 1 : décembre 2024 | Exécution 2 : décembre 2025 |
|---|---|---|
| Fenêtre d'entraînement | 14 oct. → 9 déc. 2024 | 13 oct. → 8 déc. 2025 |
| Courses servies et évaluées | 24 802 | 29 714 |
| MAE du champion | 5,52 min (v1) | 4,27 min (v2) |
| MAE du candidat | 4,34 min | 4,16 min |
| Écart candidat − champion | **−1,18 [−1,32 ; −1,05]** | **−0,11 [−0,15 ; −0,08]** |
| Référence sans apprentissage (médiane par trajet et tranche horaire) | 5,82 min | 5,89 min |
| Pire variation par arrondissement de départ | −7,0 % (Brooklyn) | +1,1 % (Queens) |
| Contrôle « 1 ou 2 passagers : écart ≤ 1 min » (part des trajets) | 97,3 % (champion 96,3 %) | **87,7 %** (champion 92,3 %, minimum 90,3 %) |
| Latence p95 d'une requête unitaire | 23 ms | 16 ms |
| Décision | **promu** | **refusé** |
| Durée totale (entraînement compris) | 5 min 40 s | 5 min |

La MAE du champion recalculée par la porte est identique, à 0,0001 min près, à celle des prédictions
réellement servies et journalisées. La seconde exécution est refusée alors que le candidat est plus précis :
il s'appuie davantage sur le nombre de passagers. Pour 12,3 % des trajets, passer de 1 à 2 passagers
change sa prédiction de plus d'une minute, contre 7,7 % pour le champion. Or le nombre de passagers manque
dans 28,5 % des courses de décembre 2025 (projet 21). La tolérance de 2 points vient du projet 20.

**Le service.** 115 200 prédictions, 0 erreur, y compris pendant le rechargement : v1 en a servi 51 557,
v2 63 643. La latence p95 de `/predict` reste vers 20 ms, avec un maximum de 39 ms pendant les
entraînements, qui tournent sur la même machine à 4 cœurs. 114 852 prédictions et 114 251 durées réelles
ont été écrites dans le bucket `evenements`, avec 0 échec ; le reste attendait dans le dernier lot en
mémoire au moment du relevé.

**Le contrat de données a bloqué de vraies données.** Sur 10 mois ingérés, 7 sont acceptés. Octobre,
novembre et décembre 2025 partent en quarantaine : leur durée médiane dépasse celle de janvier 2024 de
26,7 %, 25,4 % et 27,0 %, pour un seuil de 25 %. Les données ne sont pas corrompues : les courses se sont
réellement allongées (médiane de 11,75 min en janvier 2024, 14,9 min fin 2025), comme le montre aussi le
rejeu du projet 21. J'ai levé la quarantaine moi-même, en tant qu'opérateur, avec `make liberation`. Le
motif est écrit dans le rapport du contrôle, à côté des contrôles en échec.

![Grafana : tableau de bord de la plateforme à la fin de la démonstration](reports/figures/grafana_plateforme.png)

## Architecture

```mermaid
flowchart LR
    SRC[(Mois bruts<br/>TLC)] -->|contrat de données| ING[ingestion]
    ING -->|brut/ ou quarantaine/| LAC[(bucket lac)]
    APP[Application] -->|/predict · /retour| API[Service de prédiction]
    API -->|alias « champion »<br/>toutes les 15 s| MLF[MLflow<br/>suivi + registre]
    API -->|événements<br/>écriture seule| EV[(bucket evenements)]
    MLF --- PG[(PostgreSQL)]
    MLF --- ART[(bucket mlflow)]
    API -->|/metrics| PROM[Prometheus]
    PROM -->|règles d'alerte| AM[Alertmanager]
    AM -->|webhook + jeton| CTRL[Contrôleur]
    CTRL -->|lecture| LAC
    CTRL -->|lecture| EV
    CTRL -->|entraîne · porte · alias| MLF
    PROM --> GRAF[Grafana]
```

| Service | Rôle | Droits sur le stockage |
|---|---|---|
| `garage` | stockage objet compatible S3, un nœud | — |
| `stockage-init` | crée les buckets et une clé par service, avec leurs droits (API d'administration de Garage) | administrateur |
| `postgres` | base du serveur MLflow (expériences, registre, alias) | — |
| `mlflow` | suivi d'expériences et registre ; sert les artefacts (les clients n'ont pas de clé S3) | `mlflow` : lecture-écriture |
| `api` | prédictions, retours, métriques ; recharge la version « champion » sans interruption | `evenements` : **écriture seule** |
| `controleur` | reçoit les alertes, réentraîne, passe la porte, promeut | `lac`, `evenements` : lecture seule |
| `prometheus` · `alertmanager` · `grafana` | métriques, règles d'alerte, routage vers le contrôleur, tableau de bord | — |
| `ingestion` · `initialisation` (tâches) | contrat de données puis dépôt dans le lac · premier champion | `lac` : lecture-écriture · lecture |

## Démarche

### 1. La boucle

1. **Ingestion.** Chaque mois brut passe le contrat de données du projet 20 (volume, durées, zones, PSI). Un mois
   conforme entre dans `lac/brut/`, un mois refusé va en `lac/quarantaine/` et n'est jamais lu par l'entraînement.
   Seul un opérateur peut l'en sortir (`make liberation`), avec un motif écrit dans le rapport du contrôle.
2. **Service.** L'API sert la version du registre qui porte l'alias `champion`. Chaque prédiction et chaque durée
   réelle sont journalisées par lots Parquet dans le bucket `evenements`, avec la version qui a servi.
3. **Surveillance.** Prometheus calcule l'alerte du projet 21 : MAE glissante au-dessus de 110 % de la référence
   (3,817 min) pendant 10 minutes. Alertmanager la transmet au contrôleur (webhook authentifié).
4. **Réentraînement.** Le contrôleur prend les retours de production des 7 derniers jours comme période
   évaluée, entraîne un candidat sur les 8 semaines du lac qui la **précèdent** (aucun chevauchement), avec la
   recette exacte du champion, et l'enregistre dans le registre.
5. **Porte.** Le candidat doit faire **mieux** que le champion sur les courses que le champion a réellement
   servies (borne haute de l'IC à 95 % de la différence de MAE < 0, bootstrap apparié par heure), battre la
   référence sans apprentissage, ne dégrader aucun arrondissement de plus de 10 %, et passer les contrôles de
   comportement, de schéma et de latence du projet 20.
6. **Promotion.** Accepté : l'alias `champion` passe au candidat, l'ancien devient `precedent`. Le service
   interroge le registre toutes les 15 s, charge la nouvelle version à côté de l'ancienne et bascule d'un coup
   (18 s après la promotion dans la démonstration). Refusé : rien
   ne bouge en production ; la version et le rapport de la porte restent dans le registre pour l'enquête.
   `make rollback` remet `precedent` en service.

### 2. Pourquoi une porte qui exige la supériorité

Le projet 21 a rejoué quatre politiques de réentraînement sur 91 semaines de vraies courses. Réentraîner
chaque mois sur les deux mois précédents a fait **moins bien** que de garder le modèle de départ (+0,057 min
de MAE [+0,031 ; +0,085]). Réentraîner sur alerte de performance n'a rien gagné en moyenne
(+0,009 [−0,016 ; +0,034]), pour 15 réentraînements. Un modèle plus récent n'est donc pas meilleur par
défaut : une fenêtre de huit semaines apprend une saison, et la saison change.

La porte du projet 20 exigeait la non-infériorité, c'est-à-dire qu'elle acceptait un modèle à peine moins
bon. C'est adapté à une livraison mensuelle planifiée. Ici, le réentraînement est déclenché par une alerte
alors qu'un modèle fonctionne déjà. Le candidat ne le remplace que s'il le **bat** sur les courses que ce
modèle a réellement servies. La période évaluée est la semaine en alerte, et l'entraînement s'arrête juste
avant : aucun des deux modèles n'a vu ces courses. Un refus n'est pas une panne. La production ne bouge pas,
et le candidat reste dans le registre avec le rapport de la porte.

### 3. Sécurité et exploitation

- **Moindre privilège.** Une clé de stockage par service. Vérifié dans la pile : avec sa clé, le service de
  prédiction écrit dans `evenements` mais ne peut ni le relire ni toucher au lac (403) ; seul le serveur MLflow
  détient la clé du bucket des artefacts.
- **Secrets.** `make secrets` génère `deploy/.env` (jetons, mots de passe, clés S3) et `deploy/secrets/`, jamais
  versionnés ; chaque conteneur ne reçoit que les siens. Deux jetons distincts pour le contrôleur : celui
  d'Alertmanager n'ouvre que `/alertes`, celui de l'opérateur que le déclenchement manuel.
- **Pannes prévues.** Stockage indisponible : les lots d'événements restent en mémoire et sont réessayés (alerte
  `PlateformeEvenementsNonEcrits`). Version qui ne se charge pas : l'ancienne reste servie (alerte
  `PlateformeRechargementEnEchec`). Pipeline en échec : visible dans `/executions` et dans Prometheus.
  Alertes répétées : une seule exécution à la fois, puis un délai de carence (une heure par défaut,
  `PLATEFORME_CARENCE_S`). Après un refus, le pipeline ne réentraîne pas tant que rien n'a changé (même
  champion, même fenêtre d'apprentissage, mêmes retours) : décision `inchange`, sans nouvelle version. Sans ce
  contrôle, la pile de démonstration laissée allumée relançait, à chaque renvoi de l'alerte, un entraînement
  sur les mêmes 1,5 million de courses, pour le même refus.
- **Ports.** Tout est publié sur `127.0.0.1` uniquement ; Garage et PostgreSQL ne sont pas publiés du tout.

## À retenir

- **Une bonne porte sait dire oui et non, pour des raisons différentes.** Elle a promu un candidat nettement
  meilleur (−1,18 min) et refusé un candidat plus précis mais moins plausible sur une propriété fixée
  d'avance. Ce second refus se discute : c'est une décision métier, et le rapport complet est dans le
  registre pour la prendre.
- **La fenêtre d'entraînement compte autant que le déclencheur.** Sur la même semaine du 9 décembre 2024, le
  modèle du projet 21 entraîné jusqu'au 1er décembre faisait 0,44 min de plus que son modèle de départ. Le
  candidat de la plateforme, entraîné jusqu'au 8 décembre, fait 1,18 min de moins que son champion. Les deux
  modèles ne sont pas identiques, mais une semaine récente de plus suffit à renverser le verdict.
- **Un contrat de données à référence fixe finit par bloquer la réalité.** Un changement durable
  (l'allongement des courses) ressemble à une corruption quand on le compare à janvier 2024. La quarantaine
  avec levée tracée garde un humain dans la boucle. Une référence glissante éviterait l'alerte.
- **Rien ne change en production sans preuve, et rien ne s'interrompt.** Chargement à côté de l'ancienne
  version puis bascule d'un coup : 0 erreur sur 115 200 requêtes. Retour arrière en une commande.

## Lancer le projet

```bash
make install                                   # paquets des projets 19, 20 et 24
make test                                      # tests unitaires et boucle complète en local (sans Docker)
make test-alertes                              # règles Prometheus (promtool)
bash ../19-experiment-tracking/scripts/get_data.sh 2024-{01..03} 2024-{09..12} 2025-{10..12}
make secrets image                             # secrets locaux (deploy/.env, jamais versionné), image
PLATEFORME_CARENCE_S=600 make up               # pile Docker (carence de 10 min pour la démo)
make ingestion                                 # contrat de données, mois dans le lac (ou en quarantaine)
make liberation MOIS="2025-10 2025-11 2025-12" MOTIF="..."   # décision d'opérateur, tracée
make initialisation                            # premier champion
make demo PY=python                            # une semaine normale puis deux semaines dégradées (≈ 50 min)
```

Grafana : http://127.0.0.1:3000 · MLflow : http://127.0.0.1:5000 · Prometheus : http://127.0.0.1:9090 ·
Alertmanager : http://127.0.0.1:9093. `make status` liste les versions et leurs alias, `make rollback` revient à
la version précédente, `make clean` supprime la pile et ses volumes.

## Structure

```
src/mlplatform/
  config.py      adresses (environnement), fenêtres, seuils de la porte, délai de carence
  storage.py     même interface pour un bucket S3 et un dossier local
  garage.py      initialisation idempotente du stockage : buckets, clés, droits exacts
  ingest.py      contrat de données (projet 20) puis lac, levée de quarantaine, copie locale
  events.py      journal des prédictions et des retours, par lots Parquet
  registry.py    versions, alias, chargement d'une version (booster + référence de dérive)
  training.py    fenêtre de dates du lac → modèle (recette du projet 20) → registre
  gate.py        porte de promotion sur les retours de production
  pipeline.py    boucle complète, premier champion, promotion, retour arrière
  serving.py     service FastAPI, rechargement à chaud, métriques, journal
  controller.py  webhook d'Alertmanager, exécution unique, délai de carence
  loadgen.py     client de démonstration (courses réelles d'une semaine)
  timeline.py    relevé de la démonstration (Prometheus, contrôleur)
  figures.py     chronologie de la démonstration
deploy/          docker-compose.yml, Dockerfile, Prometheus (règles + tests), Alertmanager, Grafana, Garage
scripts/         secrets.sh, stage_image.sh, demo.sh, dashboard.py
tests/           stockage (local et S3 simulé), Garage, contrôleur, service, boucle complète, relevé
```

## Limites et pistes

- **Pas de cloud.** Le plan visait AWS, GCP ou Azure ; je n'avais pas de compte, tout tourne donc en Docker
  Compose sur une machine. Les briques ont leur équivalent direct : Garage → S3 ou GCS (même API, même code
  boto3), PostgreSQL → RDS ou Cloud SQL, conteneurs → ECS ou Kubernetes, `.env` → un gestionnaire de secrets.
  Piste : décrire la pile en Terraform et la déployer réellement.
- **Un seul nœud.** Garage tourne sans réplication, PostgreSQL sans sauvegarde : une panne de disque perd le
  lac et le registre. En production : stockage répliqué et sauvegardes.
- **Des données d'entraînement trop fraîches.** Le contrôleur suppose que le lac contient les courses jusqu'à
  la veille de la période évaluée. En réalité la TLC publie chaque mois avec environ deux mois de retard. Une
  vraie plateforme s'entraînerait sur ses propres retours de production (le bucket `evenements`, que le code
  sait déjà joindre).
- **Un rejeu accéléré.** Une semaine de courses passe en 18 à 25 minutes, à 40 requêtes par seconde. Les
  durées d'alerte (10 minutes) sont donc courtes à l'échelle de la semaine rejouée.
- **Un contrôleur sans file d'attente.** Une exécution interrompue (redémarrage du conteneur) est perdue, sans
  conséquence pour la production puisque rien n'a été promu. Piste : un orchestrateur (Airflow, Prefect,
  Argo) avec reprise et historique.
- **Une image de 1,43 Go**, la même pour le service et l'entraînement. Le service n'a besoin que de LightGBM et
  du client MLflow : une image dédiée serait bien plus légère.
- **La porte juge la semaine passée, le modèle sert la suivante.** Le candidat est évalué sur la semaine qui a
  déclenché l'alerte, puis il sert les semaines d'après. Le projet 21 montre que l'avantage ne se transfère pas
  toujours d'une semaine à l'autre. Dans la démonstration, le trafic après la promotion vient de la même
  semaine : la baisse de MAE visible ensuite est donc optimiste.
- **Pas de promotion manuelle.** Un refus discutable comme celui de décembre 2025 ne peut être levé que par
  un nouveau candidat : relancer le pipeline sur les mêmes données ne réentraîne rien. Piste : une promotion
  forcée avec motif, tracée comme la levée de quarantaine.
- **Pas de déploiement progressif.** La bascule est immédiate. Piste : un mode « ombre » où le candidat prédit
  en parallèle sur le trafic réel, ce qui donnerait à la porte une comparaison sur les mêmes requêtes sans
  aucun risque.
