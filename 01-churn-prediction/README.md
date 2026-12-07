# 01 · Prédiction du churn client avec optimisation du profit

> Identifier les clients d'un opérateur télécom qui vont résilier, et décider **qui contacter** pour une
> offre de rétention de façon à **maximiser le profit** de la campagne, pas seulement l'accuracy.

**Stack :** Python · pandas · scikit-learn · LightGBM · XGBoost · matplotlib · pytest

## Résultats (jeu de test tenu à l'écart, 1 409 clients)

| Métrique | Valeur |
|---|---|
| ROC-AUC | **0,849** |
| PR-AUC (base aléatoire : 0,265) | **0,664** |
| Lift sur le top 10 % des scores | **×2,85** |
| Rappel / précision au seuil métier (0,36) | 73 % / 58 % |
| Brier score (calibration) | 0,162 → **0,134** après calibration |
| **Profit de la campagne** | **+39 400 $** (contre −26 600 $ si on contacte tout le monde) |

Le seuil optimisé pour le profit rapporte **+16 %** de plus que le seuil par défaut de 0,5 (33 800 $).

![Évaluation](reports/figures/evaluation.png)

## Démarche

1. **Nettoyage** (`data.py`) : `TotalCharges` vide pour les 11 clients avec `tenure = 0`. Ce ne sont
   pas des valeurs manquantes : ces clients n'ont encore rien payé, donc la valeur est 0.
   Les colonnes sont normalisées en snake_case et les identifiants uniques sont contrôlés.
2. **Feature engineering** : nombre de services souscrits, dépense mensuelle moyenne réelle, ancienneté
   en tranches, contrat mensuel, paiement automatique.
3. **Comparaison de 4 modèles** : régression logistique, Random Forest, XGBoost et LightGBM. Chacun est
   optimisé (`RandomizedSearchCV`, 20 itérations) en **validation croisée stratifiée à 5 folds** sur le
   train uniquement, avec la PR-AUC comme critère (adaptée au déséquilibre 26/74).
4. **Calibration** : la pondération des classes (`scale_pos_weight`) déforme les probabilités. Une
   calibration de Platt les rend fiables, ce qui compte quand l'API renvoie « 63 % de risque ».
   On utilise `ensemble=False` (un modèle et un calibrateur, plutôt que 5 copies) : la latence de
   l'API est divisée par 5 pour une qualité identique.
5. **Seuil métier** : il est choisi sur les prédictions *out-of-fold* du train (pas de fuite vers le
   test), en maximisant le profit de la campagne :
   `profit = Σ (churners contactés × facture × 12 mois × 35 % de succès) − 100 $ × nb de contacts`
6. **Évaluation unique** sur le test : ROC, PR, calibration, courbe de profit, lift par décile.

### Comparaison des modèles (CV 5 folds)

| Modèle | ROC-AUC | PR-AUC |
|---|---|---|
| LightGBM | 0,850 ± 0,012 | 0,670 ± 0,021 |
| XGBoost | 0,848 ± 0,013 | 0,669 ± 0,024 |
| Random Forest | 0,847 ± 0,010 | 0,665 ± 0,021 |
| Régression logistique | 0,848 ± 0,011 | 0,662 ± 0,015 |

**Ce qu'il faut en retenir :** les écarts sont plus petits que l'écart-type entre folds. Sur ce jeu de
données tabulaire de petite taille, la régression logistique est quasiment aussi bonne que le boosting.
En production, elle se défendrait même très bien (interprétabilité, simplicité). Le gain réel du projet
vient du **seuil métier** et de la **calibration**, pas du choix d'algorithme.

![Comparaison](reports/figures/model_comparison.png)

## Lancer le projet

```bash
pip install -e ".[dev]"        # depuis ce dossier, dans un venv
bash ../scripts/download_data.sh
python -m churn.train          # ~1 min sur 4 cœurs : modèle, metrics.json, figures
python -m pytest -q            # 9 tests
```

Sorties : `models/churn_model.joblib` (pipeline complet + seuil), `reports/metrics.json`,
`reports/leaderboard.csv`, `reports/figures/`.

## Structure

```
src/churn/
  config.py     chemins + hypothèses business (coût de l'offre, taux de succès)
  data.py       chargement, nettoyage, features
  features.py   ColumnTransformer (sérialisé avec le modèle : même préprocessing en prod)
  business.py   fonction de profit et optimisation du seuil
  train.py      tuning, CV, calibration, seuil, évaluation
  evaluate.py   métriques et figures
tests/          tests unitaires (nettoyage, features, profit) et d'intégration (pipeline)
```

## Limites et pistes

- Les hypothèses business (coût de l'offre à 100 $, 35 % de succès) sont fictives et paramétrables
  dans `config.py`. En entreprise, on les mesurerait avec un test A/B.
- Le modèle prédit **qui** va partir, pas **qui sera sensible à l'offre**. L'étape suivante serait un
  *uplift model*.
- L'explicabilité (SHAP) est traitée dans le projet [04-churn-explainability](../04-churn-explainability)
  et la mise en production dans [06-churn-scoring-api](../06-churn-scoring-api).

*Données : [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), 7 043 clients.*
