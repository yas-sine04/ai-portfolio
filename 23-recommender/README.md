# 23 · Recommandation de jeux vidéo : collaboratif, contenu et tendance

> Recommander dix articles à chacun des 94 762 joueurs de la catégorie Jeux vidéo d'Amazon, évalué comme
> en production : apprentissage sur le passé, mesure sur la période suivante (découpage temporel officiel
> d'Amazon Reviews 2023). Premier constat : **la popularité des 6 derniers mois bat tous les modèles
> personnalisés classiques** (ItemKNN, EASE, contenu, hybride). Mélanger l'hybride à cette tendance
> **double le NDCG@10 de la popularité sur le test** : 0,0235 contre 0,0113, écart apparié +0,0122
> [+0,0104 ; +0,0141]. Limite assumée : ce modèle ne propose aucune nouveauté, alors que 36 % des achats
> de la période test en sont.

**Stack :** EASE (Steck, 2019) · ItemKNN · multilingual-e5-small (Transformers, PyTorch CPU) · SciPy
(matrices creuses) · FastAPI · matplotlib · pytest · ruff · Amazon Reviews 2023 (McAuley Lab)

![NDCG@10 sur la période test](reports/figures/resultats_test.png)

*Chaque modèle est réglé sur la période de validation, réappris sur apprentissage + validation, puis mesuré
une seule fois sur la période test. À gauche, tous les achats comptent, nouveautés comprises ; à droite,
seulement les jeux déjà présents à l'apprentissage, comme dans la plupart des articles.*

## Résultats

### Données et protocole

| Période | Avis | Joueurs | Articles | Dates |
|---|---|---|---|---|
| Apprentissage | 736 827 | 91 562 | 22 976 | oct. 1999 → 11 août 2021 |
| Validation | 34 510 | 15 655 | 7 620 | 11 août 2021 → 16 juil. 2022 |
| Test | 43 249 | 13 963 | 7 671 | 16 juil. 2022 → 2 sept. 2023 |

Un avis laissé sur un article vaut un achat, quelle que soit la note (signal implicite). La catégorie
mélange jeux, consoles et accessoires. Pour chaque joueur déjà connu, le modèle propose 10 articles qu'il
n'a pas encore achetés ; ses achats de la période suivante servent de cibles.

| Lignes cibles du test | Nombre | Part |
|---|---|---|
| Joueurs nouveaux (aucun achat avant) : non évalués, servis par la popularité | 13 959 | 32 % |
| Évaluées (12 179 joueurs connus) | 29 290 | 68 % |
| … dont jeux apparus pendant la période test (1 542 jeux) | 10 529 | 36 % des évaluées |

Indicateurs : NDCG@10 et Recall@10 par joueur, puis moyenne. Intervalles à 95 % par bootstrap des joueurs
(2 000 tirages), écarts appariés sur les mêmes joueurs.

### Sur le test

| Modèle (réglage choisi sur la validation) | NDCG@10 | Recall@10 | Au moins un achat dans le top 10 | NDCG@10, jeux déjà connus | Écart de NDCG@10 avec la popularité | Catalogue recommandé | Nouveautés recommandées |
|---|---|---|---|---|---|---|---|
| Popularité (180 derniers jours) | 0,0113 [0,0102 ; 0,0125] | 0,0222 | 4,4 % | 0,0149 | — | 0,1 % | 0 % |
| ItemKNN (k = 400) | 0,0063 [0,0053 ; 0,0073] | 0,0097 | 2,0 % | 0,0082 | −0,0050 [−0,0065 ; −0,0035] | 72,1 % | 0 % |
| EASE (λ = 100) | 0,0086 [0,0075 ; 0,0098] | 0,0136 | 2,7 % | 0,0111 | −0,0027 [−0,0042 ; −0,0011] | 25,2 % | 0 % |
| Contenu (demi-vie 2) | 0,0077 [0,0067 ; 0,0089] | 0,0122 | 2,4 % | 0,0078 | −0,0036 [−0,0052 ; −0,0020] | 59,1 % | 9,5 % |
| Hybride EASE + contenu (α = 0,9) | 0,0103 [0,0092 ; 0,0116] | 0,0175 | 3,4 % | 0,0132 | −0,0010 [−0,0026 ; +0,0007] | 42,3 % | 0,8 % |
| **Hybride + popularité récente (β = 0,1)** | **0,0235 [0,0216 ; 0,0254]** | **0,0397** | **6,8 %** | **0,0302** | **+0,0122 [+0,0104 ; +0,0141]** | 16,5 % | 0 % |

Sur les seuls jeux déjà connus, l'écart du modèle retenu avec la popularité est de +0,0154
[+0,0131 ; +0,0177]. Les valeurs absolues sont faibles : le catalogue compte 25 612 articles et 72 %
des joueurs évalués n'achètent qu'un ou deux articles pendant la période. Seules les comparaisons ont du
sens.

### La tendance du moment compte plus que l'historique

Sur la validation, la popularité calculée sur toute la période (0,0041) fait trois fois moins bien que
celle des 180 derniers jours (0,0131). Avec 22 ans d'historique, ce qui s'achète maintenant n'est pas ce
qui s'est le plus acheté. Les modèles collaboratifs apprennent les achats conjoints sur tout l'historique
et ne savent pas ce qui est actuel. C'est un résultat connu : bien calculée, la popularité récente est
une référence redoutable (Ji et al., SIGIR 2020).

D'où la famille « hybride + popularité récente » : score = (1 − β) · hybride + β · popularité récente
(logarithme des achats sur 180 jours, ramené à [0, 1]). La popularité sert d'a priori commun ; l'hybride
réordonne les articles en vogue selon les goûts du joueur. La popularité seule puise dans les 15 mêmes
articles pour tout le monde (0,1 % du catalogue) ; le mélange en couvre 16,5 %.

![NDCG@10 selon la longueur de l'historique](reports/figures/par_historique.png)

Le modèle retenu bat la popularité à toutes les longueurs d'historique : de 0,0203 contre 0,0139 pour les
1 482 joueurs à 1 ou 2 achats, à 0,0249 contre 0,0159 pour les 637 joueurs à 21 achats et plus.

### Choix sur la validation

| Famille | Réglages essayés (NDCG@10 sur la validation) | Retenu |
|---|---|---|
| Popularité | toute la période 0,0041 · 30 j 0,0103 · 90 j 0,0122 · **180 j 0,0131** · 365 j 0,0106 | 180 jours |
| ItemKNN | k = 50 : 0,0044 · 100 : 0,0043 · 200 : 0,0046 · **400 : 0,0047** | k = 400 |
| EASE | **λ = 100 : 0,0082** · 300 : 0,0079 · 1 000 : 0,0079 · 3 000 : 0,0078 | λ = 100 |
| Contenu | **demi-vie 2 : 0,0078** · 5 : 0,0071 · 20 : 0,0064 | 2 achats |
| Hybride | α = 0,1 : 0,0086 · 0,25 : 0,0087 · 0,5 : 0,0091 · 0,75 : 0,0098 · **0,9 : 0,0107** | α = 0,9 |
| Hybride + tendance | **β = 0,1 : 0,0205** · 0,25 : 0,0202 · 0,5 : 0,0158 · 0,75 : 0,0136 | β = 0,1 |

La validation s'est faite en deux passes, avant toute lecture du test. Après la première, la popularité
récente battait tous les modèles personnalisés, et le meilleur α (0,75) était au bord de la grille. J'ai
donc ajouté α = 0,9 et la famille « tendance ». La première passe est gardée dans
`reports/validation_passe1.json` ; la seconde, dans `reports/validation.json`, en reproduit les chiffres à
l'identique et ajoute les nouveaux réglages.

α = 0,9 ne veut pas dire « 90 % de contenu ». Pour un même joueur, les cosinus du modèle de contenu
tiennent entre 0,81 et 0,90 (centiles 1 et 99, moyenne sur 200 joueurs), alors que le score collaboratif
est ramené à [0, 1]. À α = 0,9, les deux parties pèsent à peu près autant. Pour β, 0,1 et 0,25 font
presque jeu égal : c'est un plateau, pas un bord à repousser.

### Le service

`python -m recsys export` réapprend les modèles retenus sur les trois périodes (94 762 joueurs,
25 612 articles, 40 s). Le service FastAPI expose trois routes :

| Route | Réponse |
|---|---|
| `GET /recommandations/{joueur}` | top 10 de l'hybride + tendance, sans les articles déjà achetés ; popularité récente pour un joueur inconnu |
| `GET /semblables/{article}` | 10 articles les plus proches par le contenu |
| `GET /health` | nombre de joueurs et d'articles chargés |

Exemple réel : un joueur dont les derniers achats sont une Xbox One X, une manette PowerA et un casque
pour Xbox reçoit des manettes Xbox, un casque Turtle Beach et une PS5. Les semblables de « The Legend of
Zelda: Ocarina of Time » sont des amiibo Link, « The Legend of Zelda » et la version 3DS du même jeu.
Latence de `/recommandations`, mesurée sur 280 joueurs tirés au hasard (requêtes successives, en local) :
médiane 3,6 ms, p95 4,3 ms. Les artefacts pèsent 767 Mo, dont 576 Mo pour la matrice d'EASE.

## Démarche

1. **Données** : le découpage temporel officiel d'Amazon Reviews 2023 (5-core, horodatage absolu). Aucun
   découpage aléatoire : le modèle ne voit jamais le futur.
2. **Ensembles d'évaluation** : joueurs connus, articles pas encore achetés. Les joueurs nouveaux sont
   comptés et exclus ; les jeux apparus pendant la période cible sont gardés, et deux populations sont
   mesurées : tous les achats, ou seulement les jeux déjà connus (protocole habituel).
3. **Références** : popularité globale et popularité récente, sur plusieurs fenêtres.
4. **Collaboratif** : ItemKNN (cosinus entre articles, k voisins) et EASE (Steck, 2019), un auto-encodeur
   linéaire à solution exacte, restreint aux 12 000 articles les plus fréquents (matrice dense en float32).
5. **Contenu** : chaque article est décrit par son titre, ses catégories, sa marque et le début de sa
   description, encodés par multilingual-e5-small. Le profil d'un joueur est la moyenne de ses articles,
   les plus récents pesant davantage (demi-vie en nombre d'achats). C'est le seul modèle capable de
   recommander un article que personne n'a encore acheté.
6. **Hybride, puis tendance**, réglés sur la validation (voir plus haut).
7. **Test** : configurations retenues, réapprises sur apprentissage + validation, mesurées une seule fois.
   Bootstrap des joueurs et écarts appariés avec la popularité.
8. **Service** : export des modèles appris sur toutes les périodes, API FastAPI, contrôle de latence.

## À retenir

- **Quand on évalue sur la période suivante, la tendance décide.** La popularité des 180 derniers jours
  bat EASE, ItemKNN et le contenu ; calculée sur tout l'historique, elle fait trois fois moins bien.
- **Personnaliser ce qui est en vogue marche mieux que l'un ou l'autre.** Le mélange double le NDCG@10 de
  la popularité et bat l'hybride seul, sur toutes les longueurs d'historique.
- **La précision et la nouveauté tirent en sens inverse.** Le modèle de contenu est le seul à proposer des
  nouveautés (9,5 % de ses recommandations), mais il est moins précis. Le modèle retenu n'en propose
  aucune, alors qu'elles font 36 % des achats évalués.
- **Un poids de mélange ne se lit pas sans regarder l'échelle des scores.** α = 0,9 équilibre en fait
  deux scores d'amplitudes très différentes.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate
make install
make data          # Amazon Reviews 2023, jeux vidéo : 3 fichiers de découpage et les métadonnées (550 Mo)
make validation    # 26 min la première fois (encodage de 24 070 articles), 5 min ensuite
make test-final    # 2 min, lecture unique du test
make export figures
make serve         # http://127.0.0.1:8000/docs
make test          # 7 tests sur un petit marché synthétique
```

## Structure

```
23-recommender/
├── src/recsys/
│   ├── data.py         # découpages, index joueurs × articles, nouveautés, ensembles d'évaluation
│   ├── models.py       # popularité, ItemKNN, EASE
│   ├── content.py      # textes des articles, encodage e5, modèle de contenu, hybride, tendance
│   ├── metrics.py      # top-K, Recall et NDCG, bootstrap, écarts appariés
│   ├── experiment.py   # grilles sur la validation, test final, par longueur d'historique, export
│   ├── service.py      # API FastAPI
│   ├── figures.py
│   └── cli.py          # python -m recsys validation | test | export | figures
├── tests/              # marché synthétique à deux communautés
├── reports/            # validation (2 passes), test.json, journaux, figures
└── scripts/get_data.sh
```

## Limites et pistes

- **Aucune nouveauté recommandée par le modèle retenu.** Les jeux apparus pendant la période n'ont pas
  d'historique de popularité, donc un a priori nul. Pistes : leur donner l'a priori de leurs voisins par le
  contenu, ou réserver quelques places aux nouveautés. À régler sur la validation, puis à mesurer sur une
  période postérieure, puisque ce test a déjà été lu.
- **Joueurs nouveaux non évalués** (32 % des lignes cibles du test) ; le service leur sert la popularité
  récente.
- **Grilles étendues après une première passe de validation.** Le test n'avait pas été lu, mais la famille
  retenue a été ajoutée au vu de la validation ; c'est écrit ici plutôt que caché.
- **Un avis n'est pas un achat**, et la catégorie mélange jeux et accessoires : beaucoup de
  recommandations sont des manettes ou des casques.
- **EASE limité aux 12 000 articles les plus fréquents** par la mémoire (matrice dense de 576 Mo).
- **Évaluation hors ligne uniquement** : pas de test A/B, pas de mesure de l'effet des recommandations
  sur les achats.
- **Service sans image Docker**, contrairement aux projets 06, 12 et 24.
