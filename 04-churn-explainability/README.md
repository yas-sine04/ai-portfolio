# 04 · Explicabilité du modèle de churn : pourquoi ce client part-il ?

> Un score de 86 % ne suffit pas à un conseiller client : il lui faut **la raison** pour proposer la
> bonne offre. Ce projet explique le modèle du [projet 01](../01-churn-prediction) au niveau global
> (ce qui pilote le churn) et local (ce client-ci), et analyse **où le modèle se trompe**.

**Stack :** SHAP (TreeExplainer) · scikit-learn (importance par permutation) · LightGBM · pandas · matplotlib

## Ce que le modèle a appris

![Importance globale](reports/figures/global_importance.png)

1. **L'engagement contractuel est le premier facteur.** Un contrat sans engagement augmente fortement
   le risque, un contrat de 2 ans le réduit fortement.
2. **Le risque est maximal le premier mois** puis décroît avec l'ancienneté. Il devient négatif après
   environ 2 ans. Les 6 premiers mois sont la fenêtre critique pour l'onboarding.
3. **Au-delà de ~95 $/mois de facture, le risque grimpe nettement.** Ces clients sont sensibles au prix.
4. **Fibre et absence de services de protection** (sécurité en ligne, support technique) augmentent le
   risque. Les services d'accompagnement fidélisent.

![Dépendances](reports/figures/dependence.png)

## Explications individuelles, en langage clair

`ChurnExplainer.reasons()` renvoie les 3 raisons principales, **regroupées par concept métier**. C'est
cette fonction qu'utilise l'API du [projet 06](../06-churn-scoring-api).

```
Client à 86 % de risque (est réellement parti) :
  • Ancienneté : 1 mois                (augmente le risque)
  • Contrat sans engagement : oui      (augmente le risque)
  • Sécurité en ligne : non            (augmente le risque)
```

![Explications locales](reports/figures/local_explanations.png)

## Points techniques notables

- **Regroupement des colonnes one-hot.** `contract` devient 3 colonnes après encodage. Par additivité
  de SHAP, on somme leurs contributions pour revenir à la variable d'origine. Un test vérifie que la
  partition couvre chaque colonne exactement une fois.
- **Regroupement par concept métier.** Les variables redondantes (`contract` et `is_month_to_month`) se
  *partagent* l'attribution, ce qui sous-estime chacune. Regroupées dans « engagement », elles forment
  de loin le premier facteur (0,72 contre 0,39 pour la meilleure variable seule).
- **Vérification d'exactitude.** Valeur de base + Σ SHAP = log-odds du modèle, avec une erreur
  maximale de 8·10⁻⁸ sur tout le jeu de test.
- **Deux méthodes indépendantes** : SHAP (contribution aux prédictions) et permutation (impact sur la
  performance). Corrélation de rang de Spearman : 0,67. Elles divergent sur les variables corrélées :
  permuter `contract` seul ne coûte presque rien car `is_month_to_month` porte la même information.
- **Calibration et SHAP.** Les explications sont calculées sur le modèle non calibré. La calibration
  sigmoïde est monotone, donc l'ordre des risques et le sens de chaque contribution sont préservés.

## Analyse d'erreurs : où le modèle échoue-t-il ?

| Segment | n | Taux de churn | Rappel | Précision |
|---|---|---|---|---|
| Contrat sans engagement | 773 | 42,6 % | **80 %** | 58 % |
| Contrat 1 an | 300 | 12,0 % | **6 %** | 50 % |
| Contrat 2 ans | 336 | 2,7 % | **0 %** | — |
| Ancienneté 0-6 mois | 311 | 55,6 % | 86 % | 67 % |
| Ancienneté 4 ans et plus | 450 | 7,8 % | 17 % | 30 % |

**Constat :** le modèle **ne détecte presque aucun churner sous contrat long**. 40 % des churners
manqués ont un contrat d'un ou deux ans. Ils ont en moyenne 30 mois d'ancienneté, contre 11 pour les
churners détectés. Le classement *à l'intérieur* de ces segments reste correct (ROC-AUC ~0,76), mais le
seuil global ne les atteint jamais.

**Recommandation :** utiliser un seuil (ou un modèle) dédié aux contrats longs, à cibler avant la date
d'échéance du contrat. Cette variable manque au jeu de données et serait la plus utile à ajouter.

**Équité :** les performances sont proches entre hommes et femmes (rappel 73 % contre 69 %, ROC-AUC
0,85 contre 0,85). Les seniors ont un taux de churn réellement plus élevé (44 % contre 23 %). Le
modèle les signale davantage, avec une précision comparable (62 % contre 56 %).

## Lancer le projet

```bash
pip install -e ../01-churn-prediction -e ".[dev]"
python -m churn_explain.analyze     # nécessite le modèle entraîné du projet 01
python -m pytest -q                 # 5 tests (additivité, partition, raisons, formatage)
```

Sorties : `reports/explainability.json`, `reports/segment_analysis.csv`, `reports/figures/`.
