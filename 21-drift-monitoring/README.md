# 21 · Suivi d'un modèle en production : dérive, performance et réentraînement

> Le modèle de durée de course des projets 19 et 20 est appris sur janvier-février 2024. Ici, il reste
> en service pendant 21 mois de vraies courses new-yorkaises (avril 2024 → décembre 2025), rejouées
> semaine par semaine. Chaque semaine, Evidently mesure la dérive des entrées et des prédictions, et la
> vraie MAE est calculée. Pour un taxi, la durée réelle est connue dès la fin de la course. La question :
> **les alertes de dérive annoncent-elles les baisses de performance ?** Sur ces données, non.
> **44 semaines sur 91** dépassent le seuil de performance. L'alerte de dérive d'Evidently en signale
> **2**, et lève 5 fausses alertes. La dégradation est saisonnière et ne se voit pas dans les entrées. Le
> projet livre aussi un service instrumenté avec FastAPI, Prometheus (5 règles d'alerte testées avec
> promtool) et Grafana. Il compare enfin 4 politiques de réentraînement sur les mêmes 91 semaines :
> **aucune ne fait mieux que de garder le modèle de départ**, et le réentraînement mensuel fait moins bien.

**Stack :** Evidently 0.7 · Prometheus 3 (règles d'alerte, tests promtool, import d'historique) ·
Grafana 12 (provisionné) · FastAPI · prometheus-client · Docker Compose · MLflow (registre) · LightGBM ·
pytest · ruff · NYC TLC Trip Records

![MAE hebdomadaire et dérive des entrées](reports/figures/suivi_hebdo.png)

*Chaque point est une semaine de 50 000 courses réelles. Le champion n'est jamais réentraîné. Les
barres orange marquent les semaines où Evidently déclare une dérive des entrées (au moins la moitié
des 6 colonnes en dérive).*

## Résultats

### Le modèle surveillé et ses seuils

| Élément | Valeur |
|---|---|
| Champion | recette du projet 19, appris sur 1,5 million de courses de janvier-février 2024 (graine 0, 96 s) |
| Mois de référence | mars 2024 (premier mois après l'entraînement) : MAE 3,470 min, biais −0,77 min |
| Alerte de performance | MAE de la semaine ≥ 110 % de la référence, soit **3,817 min** |
| Alerte de dérive des entrées | Evidently, au moins 50 % des 6 colonnes en dérive (seuil 0,1 par colonne) |
| Alerte de dérive des prédictions | score ≥ 0,1 (Wasserstein normalisée) |
| Semaines de contrôle | les 4 semaines de mars 2024, comparées à leur propre mois |

Tous les seuils ont été écrits dans `config.py` avant le premier rejeu, et l'analyse
(`analysis.py`) avant de voir les résultats. **Les semaines de contrôle mesurent le bruit de fond** :
aucune colonne en dérive, tous les scores au plus 0,046 pour un seuil de 0,1, et une MAE au plus à
104 % de la référence. Les mesures ne déclenchent donc pas d'alerte quand rien ne change.

### Les alertes de dérive n'annoncent pas les baisses de performance

| Détecteur (même semaine) | Semaines signalées | Vraies alertes | Fausses alertes | Baisses manquées | Précision | Rappel |
|---|---|---|---|---|---|---|
| Dérive des entrées (Evidently, ≥ 50 % des colonnes) | 7 | 2 | 5 | 42 | 0,29 | **0,05** |
| Dérive des prédictions (≥ 0,1) | 13 | 5 | 8 | 39 | 0,38 | 0,11 |
| Au moins une colonne d'entrée en dérive | 42 | 22 | 20 | 22 | 0,52 | 0,50 |

![Rapport Evidently de la semaine du 8 décembre 2025](reports/figures/evidently_2025-12-08.png)

*Rapport Evidently de la semaine du 8 décembre 2025 (`python -m drift_monitor evidently --semaine
2025-12-08`). C'est la pire semaine de 2025 : la MAE atteint 5,23 min, soit 151 % de la référence.
Evidently conclut pourtant « Dataset Drift is NOT detected » : seules deux colonnes dérivent, les
passagers et la zone de départ.*

La référence est l'alerte de performance : 44 semaines sur 91 (48 %). Le détecteur le plus sensible,
« au moins une colonne en dérive », fait à peine mieux que le hasard : 52 % de précision pour une base
de 48 %. Les rangs confirment l'absence de lien (ρ de Spearman avec le rapport MAE / référence,
intervalle à 95 % par bootstrap de blocs de 4 semaines) :

![Scores de dérive contre erreur relative](reports/figures/derive_contre_mae.png)

| Score hebdomadaire | ρ de Spearman [IC 95 %] |
|---|---|
| Part des colonnes d'entrée en dérive | +0,18 [−0,18 ; +0,42] |
| Dérive des prédictions | +0,04 [−0,29 ; +0,27] |
| Chacune des 6 colonnes d'entrée | de +0,04 à +0,11, tous les intervalles contiennent 0 |
| **Dérive des durées réelles** | **+0,72 [+0,45 ; +0,87]** |

**Pourquoi.** La saison ne change presque pas *qui* prend un taxi, ni *où* ni *quand* : les entrées
d'une semaine de décembre ressemblent à celles de mars. Ce qui change, c'est la relation entre ces
entrées et la durée : la circulation de mai-juin et de septembre à décembre ralentit les mêmes
trajets. Le modèle sous-estime alors les durées (biais jusqu'à −4,1 min la semaine du 9 décembre
2024). C'est une **dérive de concept**. Un détecteur qui ne regarde que les entrées ne peut pas la
voir, et les prédictions bougent peu puisque les entrées ne bougent pas.

Seule la dérive des durées réelles suit l'erreur. Mais pour la mesurer, il faut les vraies durées, et
avec elles on calcule directement la MAE. **Quand la vérité arrive vite, il faut surveiller la
performance elle-même.** Le service le fait : chaque durée réelle remonte par `/retour` à la fin de la
course.

La dégradation est réversible, et c'est un deuxième argument contre la dérive comme déclencheur. De
janvier à avril 2025, sans aucun réentraînement, le champion fait **mieux** que sur son mois de
référence (MAE 3,07 en janvier 2025). Puis les mêmes saisons reviennent : décembre 2024 à 4,66,
décembre 2025 à 4,86.

### Ce que la dérive des entrées détecte vraiment : la qualité des données

| Colonne | Semaines en dérive (sur 91) |
|---|---|
| passagers | **40** (39 en 2025, 1 fin décembre 2024) |
| zone de départ | 24 (toutes en 2025) |
| distance | 9 |
| zone d'arrivée | 4 |
| jour de la semaine | 1 |
| heure | 0 |

La colonne passagers dérive parce que la donnée se dégrade. **La part des courses sans nombre de
passagers** passe de 12,1 % en mars 2024 à 22,5 % en mars 2025, puis 28,5 % en décembre 2025 (calcul
sur les courses nettoyées, `analyse.json`). C'est une vraie anomalie de la source, et elle mérite un
ticket à l'équipe qui produit les données. Mais elle ne touche presque pas le modèle : dans le projet
19, retirer les passagers ne coûtait que 0,016 min de MAE.

La zone de départ ne dérive qu'en 2025 : score moyen 0,105 contre 0,051 en 2024. C'est l'année du
péage urbain, et la part des courses internes à la zone de péage passe de 42,2 % à 40,4 %. Sur les sept
alertes de dérive des entrées, cinq tombent l'été 2025 (30 juin, puis août), des semaines où la MAE
était acceptable.

### Le péage urbain de Manhattan n'a pas biaisé le modèle

Depuis le 5 janvier 2025, les véhicules qui entrent dans Manhattan au sud de la 60e rue paient une
redevance. Le modèle, appris avant, se trompe-t-il davantage dans cette zone ? Les 38 zones du péage
sont déduites des données : en mars 2025, au moins 95 % des départs y paient la redevance
(`cbd_congestion_fee`), contre 61 % au plus ailleurs (Central Park).

![Biais des courses internes au péage, 2024 contre 2025](reports/figures/peage_urbain.png)

Différence de différences sur le biais (prédiction − durée), de mars à décembre, 2025 contre 2024,
courses internes à la zone contre toutes les autres :

| | Biais 2024 | Biais 2025 | Variation |
|---|---|---|---|
| Courses internes à la zone de péage | −1,530 | −1,285 | +0,245 |
| Autres courses | −1,503 | −1,333 | +0,170 |
| **Différence de différences** | | | **+0,074 min [−0,052 ; +0,204]** |

L'intervalle est calculé par bootstrap de jours (303 jours par année). Aucun effet détectable : un
effet propre au péage, s'il existe, est inférieur à 0,2 min (12 secondes) sur le biais. Les deux années
suivent la même courbe saisonnière.

### Quatre politiques de réentraînement

Les quatre politiques partent du même champion (janvier-février 2024) et servent les mêmes 91 semaines.
Un modèle réentraîné entre en service la semaine suivante, avec la recette exacte du champion. Les écarts
sont appariés sur les mêmes courses, avec un intervalle à 95 % par bootstrap de jours (637 jours).

| Politique | Réentraînements | MAE sur 91 semaines | Écart avec « jamais » | Semaines en alerte |
|---|---|---|---|---|
| Jamais : le champion reste en service | 0 | **3,909** | — | 44 |
| Mensuelle : les deux mois précédents | 20 | 3,967 | +0,057 [+0,031 ; +0,085] | 47 |
| Sur alerte de performance : les 8 dernières semaines | 15 | 3,918 | +0,009 [−0,016 ; +0,034] | 48 |
| Sur alerte de dérive des entrées : les 8 dernières semaines | 1 | 4,089 | +0,180 [+0,148 ; +0,211] | 49 |

![Écart hebdomadaire de chaque politique avec le champion jamais réentraîné](reports/figures/politiques.png)

**Aucune politique ne fait mieux que de ne jamais réentraîner.**
- **Mensuelle : moins bonne, et l'écart est significatif.** Elle gagne certains mois, par exemple octobre
  2024 (−0,16 min en moyenne sur les semaines du mois), mai 2025 (−0,19) ou octobre 2025 (−0,30). Elle perd
  davantage aux changements de saison : juillet 2024 (+0,34), septembre 2024 (+0,37), décembre 2024 (+0,30),
  janvier 2025 (+0,40), décembre 2025 (+0,35). Un modèle appris sur les deux mois précédents apprend leur
  saison, et il arrive en service juste quand elle change (été, rentrée, fêtes).
- **Sur alerte de performance : à égalité avec « jamais », pour 15 réentraînements.** Elle gagne nettement
  à la fin de 2025 : d'octobre à décembre, −0,25 à −0,34 min selon le mois, quand le champion de 2024 a
  vieilli. Elle perd autant à l'été 2024 et à l'hiver 2024-2025.
- **Sur alerte de dérive : la pire.** Une seule alerte, fin juin 2025, a déclenché un réentraînement sur
  mai-juin. La fenêtre d'entraînement devient alors la nouvelle référence de dérive, et l'alerte ne s'est
  plus déclenchée pendant les 25 semaines suivantes. Le modèle d'été est donc resté en service tout
  l'automne : +0,8 à +0,95 min par mois de septembre à décembre 2025.

Réentraîner sur une fenêtre courte et récente n'est donc pas gratuit. Un nouveau modèle ne devrait
remplacer l'ancien que s'il fait mieux sur des données fraîches : c'est la porte de promotion du projet 24.

### La pile de suivi en direct

```
courses ──► /predict ─────────► prédiction             Prometheus (toutes les 5 s)   Grafana
            /retour (fin de course) ► MAE et biais glissants ──► règles d'alerte ──► 2 tableaux de bord
            /metrics                  PSI glissants des entrées   (testées par promtool)
```

Le service (`service.py`, image de 678 Mo, utilisateur non root) expose :
- les requêtes, la latence et la distribution des prédictions ;
- la MAE et le biais glissants sur les 2 000 derniers retours ;
- le PSI glissant de 4 entrées (heure, distance, zone de départ, passagers) sur les 5 000 dernières
  requêtes, contre le mois de référence. Aucun PSI n'est publié sur moins de 2 000 requêtes : au
  démarrage, une petite fenêtre donnait des valeurs bruitées.

| Alerte | Condition | Durée | Gravité |
|---|---|---|---|
| `TaxiPerformanceDegradee` | MAE glissante > 3,817 min, sur au moins 1 000 retours | 10 min | page |
| `TaxiRetoursInterrompus` | des prédictions servies, aucun retour depuis 15 min | 30 min | ticket |
| `TaxiDeriveEntrees` | PSI d'une entrée > 0,25 | 30 min | ticket |
| `TaxiLatenceElevee` | p95 de `/predict` > 200 ms | 10 min | page |
| `TaxiServiceInjoignable` | Prometheus n'atteint plus le service | 2 min | page |

La dérive des entrées n'ouvre qu'un ticket, conformément au rejeu. Les 5 règles ont des tests
unitaires (`monitoring/prometheus/tests/alertes_test.yml`, `make test-alertes`). J'ai vérifié que ces
tests échouent bien sur une règle volontairement faussée.

**Démonstration en direct** (`make demo`). Le client rejoue de vraies courses à 40 requêtes par
seconde : 6 minutes d'une semaine de mars 2024 (14 400 prédictions), puis 15 minutes de la semaine du
8 décembre 2025 (36 000 prédictions). Chaque durée réelle revient 5 secondes après sa prédiction, par lots
sur `/retour`, d'où un débit de requêtes plus faible sur cette route.

- **Performance.** La MAE glissante passe de 3,4 à 3,7 min en mars à 4,9 à 5,5 min en décembre. Le biais
  descend à −3,3 à −4,0 min : le modèle sous-estime des courses devenues plus longues.
- **Alerte de performance.** `TaxiPerformanceDegradee` passe en attente 30 secondes après la bascule,
  puis se déclenche 10 minutes plus tard, comme le prévoit sa durée.
- **Dérive.** Le PSI glissant des passagers monte à 0,21 à 0,28 (la part de courses sans nombre de
  passagers a doublé, voir plus haut). L'alerte `TaxiDeriveEntrees` passe en attente, mais ne se
  déclenche pas dans les 15 minutes : il lui faut 30 minutes au-dessus du seuil. Le PSI de la zone de
  départ monte à 0,10 à 0,13 ; ceux de l'heure et de la distance restent sous 0,02.
- **Latence.** Le p95 de `/predict` reste entre 18 et 19 ms.

![Grafana : service en direct pendant la démonstration](reports/figures/grafana_direct.png)

L'historique du rejeu est importé dans Prometheus (`make backfill`) : chaque valeur hebdomadaire est
horodatée à la fin de sa semaine, quand elle aurait été connue. Grafana l'affiche sur un second
tableau de bord, sur une plage de dates fixe.

![Grafana : historique du rejeu](reports/figures/grafana_historique.png)

## Démarche

1. **Rejouer la production plutôt que la simuler.** Le champion reste figé, et chaque semaine de 2024
   et 2025 arrive dans l'ordre. Chaque semaine est un échantillon fixe de 50 000 courses (graine = date
   de la semaine). Le rejeu complet dure environ 15 min sur 4 cœurs CPU.
2. **Un seuil métier, pas un seuil statistique.** L'alerte de performance compare la MAE à 110 % de
   celle du mois de référence. C'est la question qu'un produit se pose (« les clients attendent-ils
   plus longtemps que prévu ? »). Elle sert de vérité pour juger les détecteurs de dérive.
3. **Evidently dans sa configuration par défaut**, comme une équipe l'installerait : distance de
   Wasserstein normalisée pour les colonnes numériques, Jensen-Shannon pour les catégorielles, seuil
   de 0,1. Les 6 colonnes suivies sont celles que reçoit le service, plus deux grandeurs lisibles
   (l'heure en décimal et la distance entre les centres des zones). Un rapport HTML par semaine est
   disponible avec `python -m drift_monitor evidently --semaine 2025-12-08`.
4. **Des semaines de contrôle** dans le mois de référence, pour mesurer les fausses alertes quand
   rien ne change.
5. **Des intervalles qui respectent la dépendance temporelle.** Les semaines voisines se ressemblent,
   d'où des corrélations calculées avec un bootstrap de blocs de 4 semaines. Les courses d'un même jour
   partagent météo et trafic, d'où une différence de différences calculée avec un bootstrap de jours.
6. **Des politiques comparées sur les mêmes semaines**, avec la même recette d'entraînement et un
   délai d'une semaine avant la mise en service. Pour la politique sur alerte de dérive, la référence
   de dérive devient la fenêtre d'entraînement du nouveau modèle, comme on le ferait en production.
7. **Une pile reproductible et fermée.** Prometheus et Grafana sont provisionnés par fichiers
   (source de données, tableaux de bord générés par `scripts/dashboard.py`). Les ports n'écoutent que
   sur 127.0.0.1. Grafana exige un mot de passe administrateur et n'ouvre qu'une lecture anonyme. Le
   certificat du proxy passe en secret de build : il n'apparaît dans aucune couche de l'image.

## À retenir

- **Une alerte de dérive des entrées n'est pas une alerte de performance.** Sur 21 mois réels, elle a
  annoncé 2 semaines dégradées sur 44, et les seules dérives franches venaient d'une donnée
  dégradée sans conséquence pour le modèle. Les outils de dérive restent utiles pour la qualité des
  données et quand la vérité arrive tard (crédit, churn). Ils ne remplacent pas la mesure de la
  performance.
- **La saisonnalité se confond avec une dégradation.** Sans le rejeu de deux années, l'alerte de mai
  2024 aurait déclenché un réentraînement. Or le même modèle redevient excellent en janvier. Avant
  d'automatiser un réentraînement, il faut connaître le cycle normal de l'erreur.
- **Un événement majeur n'implique pas forcément un modèle biaisé.** Le péage urbain a changé les
  trajets payants de 38 zones, mais pas l'erreur du modèle dans ces zones. Une différence de
  différences avec intervalle le montre, une impression visuelle ne le montrerait pas.
- **Réentraîner automatiquement peut dégrader le service.** Sur 91 semaines, le réentraînement mensuel a
  fait moins bien que de garder le modèle de départ (+0,057 min [+0,031 ; +0,085]). Le réentraînement sur
  alerte de dérive a fait encore pire (+0,18 min). Une fenêtre de deux mois apprend une saison, pas l'année.
  Un réentraînement doit passer une porte qui le compare au modèle en service.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.13 ; Evidently 0.7 exige pandas < 3
make install
bash ../19-experiment-tracking/scripts/get_data.sh 2024-{01..12} 2025-{01..12}
make lint test               # ruff, puis 14 tests sur une ville miniature synthétique (environ 1 min)
make bootstrap               # champion janvier-février 2024 dans le registre MLflow local (work/)
make replay analyse          # 95 semaines (environ 15 min), puis l'analyse
make policies figures        # 4 politiques (2 h sur 4 cœurs CPU ; reprend si interrompue)
make image backfill test-alertes
GRAFANA_ADMIN_PASSWORD="$(openssl rand -hex 16)" make up
make demo SEMAINE_ALERTE=2025-12-08                    # Grafana : http://127.0.0.1:3000
make down
```

## Structure

```
21-drift-monitoring/
├── src/drift_monitor/
│   ├── config.py        seuils, fenêtres, politiques (fixés avant le rejeu)
│   ├── model.py         champion dans le registre MLflow, prédicteur, réentraînement
│   ├── windows.py       découpage en semaines, mois de référence, zones du péage
│   ├── drift.py         colonnes suivies, rapport Evidently
│   ├── replay.py        rejeu hebdomadaire : performance, dérive, sommes par jour
│   ├── analysis.py      détecteurs contre performance, corrélations, différence de différences
│   ├── policies.py      quatre politiques de réentraînement, comparaison appariée
│   ├── service.py       FastAPI instrumenté (prédiction, retours, métriques)
│   ├── export.py        contexte de l'image du service
│   ├── backfill.py      historique au format OpenMetrics pour Prometheus
│   ├── loadgen.py       trafic réel contre le service
│   └── figures.py
├── monitoring/
│   ├── docker-compose.yml               service, Prometheus, Grafana
│   ├── service/Dockerfile
│   ├── prometheus/                      configuration, règles d'alerte, tests promtool
│   └── grafana/                         provisionnement, tableaux de bord
├── scripts/dashboard.py                 génère les tableaux de bord Grafana
├── tests/                               ville miniature synthétique, 14 tests
└── reports/                             hebdo.csv, jours.csv, analyse.json, politiques.json, figures, journaux
```

## Limites et pistes

- **Un seul modèle, une seule ville.** La conclusion vaut pour un modèle dont la vérité arrive en
  quelques minutes et dont l'erreur suit les saisons. Pour un modèle de crédit, où la vérité arrive
  après des mois, la dérive des entrées reste l'un des rares signaux disponibles.
- **Evidently par défaut.** D'autres tests (PSI, Kolmogorov-Smirnov, seuils ajustés sur les semaines
  de contrôle) changeraient les taux d'alerte. Je n'ai pas cherché le réglage qui fait le mieux
  coïncider dérive et performance : ce serait ajuster le détecteur au résultat.
- **Une démonstration en direct accélérée.** Le générateur rejoue une semaine en quelques minutes,
  avec une durée réelle renvoyée 5 s après la prédiction. En production, les retours arrivent au
  rythme des courses.
- **Pistes.** Un modèle qui connaît la saison (mois, vacances scolaires, météo) pour réduire la dérive
  de concept elle-même ; un suivi de la MAE par arrondissement et par aéroport ; un réentraînement
  déclenché par la performance mais validé par la porte du projet 20.
