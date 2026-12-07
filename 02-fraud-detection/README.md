# 02 · Détection de fraude bancaire (classes très déséquilibrées)

> 284 807 transactions par carte, dont **0,17 % de fraudes**. Objectif : détecter le maximum de fraudes
> en limitant le nombre d'alertes que les analystes doivent vérifier, et le **coût total** pour la banque.

**Stack :** Python · LightGBM · XGBoost · imbalanced-learn (SMOTE, undersampling) · scikit-learn · pytest

## Résultats (période de test : les dernières ~10 h, 56 962 transactions, 75 fraudes)

| Métrique | Valeur |
|---|---|
| PR-AUC | **0,801** (IC 95 % bootstrap : 0,72 – 0,89) |
| ROC-AUC | 0,983 |
| Fraudes détectées en n'examinant que **0,1 %** des transactions | **72 %** |
| Rappel / précision au seuil métier | 81 % / 29 % (37 alertes pour 10 000 transactions) |
| **Coût total** | **3 656 €** contre 8 854 € sans modèle (**−59 %**) et 4 240 € au seuil naïf de 0,5 |

![Évaluation](reports/figures/evaluation.png)

## Les choix qui comptent (et qu'on vous demandera en entretien)

**1. Découpage temporel, pas aléatoire.** La fraude évolue dans le temps. On entraîne sur les 60 %
premiers pourcents de la chronologie, on règle le seuil sur les 20 % suivants et on évalue sur les 20 %
finaux. Un split aléatoire mélangerait passé et futur et gonflerait les scores.

**2. PR-AUC plutôt qu'accuracy ou ROC-AUC.** Un modèle qui prédit « jamais de fraude » a 99,83 %
d'accuracy. La ROC-AUC est elle aussi trompeuse ici : l'Isolation Forest obtient **0,94 de ROC-AUC mais
0,02 de PR-AUC**, autrement dit il est inutilisable en pratique.

**3. Comparaison honnête des stratégies de rééquilibrage** (validation, 57 fraudes) :

| Stratégie | PR-AUC | ROC-AUC | Rappel @ 0,1 % d'alertes |
|---|---|---|---|
| **LightGBM sans rééquilibrage** | **0,789** | 0,980 | 0,754 |
| LightGBM + SMOTE | 0,783 | 0,985 | 0,754 |
| XGBoost pondéré | 0,782 | 0,985 | 0,754 |
| LightGBM pondéré | 0,780 | 0,977 | 0,754 |
| Régression logistique pondérée | 0,778 | 0,974 | 0,737 |
| LightGBM + sous-échantillonnage | 0,771 | 0,980 | 0,754 |
| Régression logistique | 0,635 | 0,971 | 0,667 |
| Isolation Forest (non supervisé) | 0,023 | 0,936 | 0,000 |

**À retenir :** SMOTE et la pondération **n'améliorent pas** le classement des boostings. Ils déplacent
surtout les probabilités. Le vrai levier contre le déséquilibre, c'est **le choix du seuil**. Pour un
modèle linéaire, en revanche, la pondération aide beaucoup (0,64 → 0,78). Les écarts entre les meilleurs
modèles sont inférieurs au bruit (seulement 57 fraudes en validation). C'est pour cela que la métrique
de test est donnée avec un intervalle de confiance bootstrap.

**4. Seuil choisi par le coût métier**, sur la validation :
`coût = 5 € × nb d'alertes + Σ (montant + 15 € de frais) des fraudes manquées`.
Le seuil optimal (0,004) est bien plus bas que 0,5 : manquer une fraude coûte beaucoup plus cher que
vérifier une transaction. La courbe de coût est plate entre 0,004 et 0,5, donc la décision est robuste
dans cette zone.

**5. Features temps réel uniquement** : log du montant, heure (encodage cyclique sin/cos), nuit, montant
rond, montant nul. Aucune n'utilise d'information future.

## Lancer le projet

```bash
pip install -e ".[dev]"
bash ../scripts/download_data.sh
python -m fraud.train      # ~40 s : compare 8 stratégies, modèle, metrics.json, figures
python -m pytest -q        # 7 tests
```

## Structure

```
src/fraud/
  data.py      chargement + validation du schéma, features, split temporel
  models.py    8 stratégies (pondération, SMOTE, undersampling, Isolation Forest)
  costs.py     fonction de coût et seuil optimal
  metrics.py   PR-AUC, rappel à budget d'alertes fixé, IC bootstrap
  train.py     comparaison, seuil, évaluation finale, figures
```

## Limites

- Les variables V1 à V28 sont des composantes PCA anonymisées : on ne peut pas créer de features
  comportementales (vélocité par carte, historique du marchand), qui sont le levier principal en vrai.
- 48 h de données seulement, donc impossible de mesurer la dérive sur plusieurs semaines. Le monitoring
  de dérive est traité dans le projet J24.

*Données : Credit Card Fraud Detection (ULB / Worldline), 284 807 transactions européennes, septembre 2013.*
