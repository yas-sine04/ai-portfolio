# 03 · Prévision des ventes Walmart (M5) par magasin et rayon

> Prévoir les ventes journalières des **28 prochains jours** pour 70 séries (10 magasins × 7 rayons,
> 3 États américains), afin de piloter les commandes fournisseurs et les stocks.

**Stack :** DuckDB (agrégation de 46 M de lignes en 12 s) · pandas · LightGBM (point + quantiles) ·
statsmodels (Holt-Winters) · pytest

## Résultats : backtesting sur 3 fenêtres successives de 28 jours (mars à mai 2016)

| Modèle | WAPE ↓ | RMSSE ↓ | Biais |
|---|---|---|---|
| **LightGBM global** | **9,8 %** | **0,761** | −1,8 % |
| Moyenne des 4 derniers mêmes jours | 11,5 % | 0,843 | −1,6 % |
| Holt-Winters amorti (ETS) | 12,2 % | 0,862 | −6,0 % |
| Naïf saisonnier (semaine précédente) | 14,4 % | 1,057 | −5,4 % |

- LightGBM réduit l'erreur de **15 %** par rapport à la meilleure baseline et de **32 %** par rapport au
  naïf saisonnier. Il est le meilleur sur **chacune des 3 fenêtres** (10,6 / 8,9 / 9,9 %).
- C'est sur le rayon FOODS_2 que l'écart est le plus fort : 10,0 % contre 15,6 %.
  Sur HOBBIES_2, le rayon le plus bruité, tous les modèles se valent (~27 %).
- L'intervalle de prédiction à 80 % (régression quantile) couvre **75 %** des valeurs observées. Il est
  donc légèrement trop étroit (voir les limites).

![Prévisions](reports/figures/forecast_examples.png)

## Démarche

**1. Données (DuckDB).** Les 46,8 M de lignes article × jour sont jointes aux prix et aux jours SNAP
(aide alimentaire), puis agrégées en magasin × rayon × jour. On calcule un **indice de prix** pour
mesurer les promotions : prix du jour / prix médian de l'article, moyenné sur le rayon. Des contrôles
de qualité vérifient qu'il n'y a ni doublon, ni jour manquant, ni vente négative.

**2. Validation temporelle rigoureuse.** Le backtesting se fait à origine glissante : on entraîne
jusqu'au jour J, on prévoit J+1 à J+28, on décale de 28 jours et on recommence. Jamais de split
aléatoire en séries temporelles.

**3. Stratégie « directe » sans fuite.** Toutes les features d'historique utilisent un décalage
d'au moins 28 jours (lags 28 à 56 et 364, moyennes glissantes 7 à 112 jours, profil du jour de la
semaine, tendance). Au moment de prévoir, tout est donc connu, sans prévision récursive qui accumule
les erreurs. Un test unitaire le vérifie : modifier les ventes futures ne change aucune feature.

**4. Un modèle global plutôt que 70 modèles locaux.** Un seul LightGBM apprend sur toutes les séries.
Il partage ainsi l'information entre magasins et rayons (effet des fêtes, de la paie, du SNAP).
Cible : `log1p(ventes)`, ce qui stabilise la variance entre séries de tailles très différentes.

**5. Calendrier.** Les 30 événements de l'année (Super Bowl, Thanksgiving, Noël, Ramadan…) sont
codés avec la veille et le lendemain. Noël, où les magasins sont fermés, est bien capté.

![Leaderboard](reports/figures/leaderboard.png)
![Importance](reports/figures/feature_importance.png)

## Lancer le projet

```bash
pip install -e ".[dev]"
bash ../scripts/download_data.sh          # ~140 Mo de parquet M5
python -m forecast.backtest               # ~1 min : agrégation, 3 folds x 4 modèles, figures
python -m pytest -q                       # 7 tests, dont le test d'absence de fuite
```

## Structure

```
src/forecast/
  data.py       agrégation SQL DuckDB + contrôles qualité + parsing des jours fériés
  features.py   calendrier, lags >= 28 j, moyennes glissantes, indice de prix
  models.py     naïf saisonnier, moyenne par jour de semaine, ETS, LightGBM global + quantiles
  metrics.py    WAPE, RMSSE (métrique M5), biais, couverture d'intervalle
  backtest.py   backtesting à origine glissante, rapports et figures
```

## Limites et pistes

- **Intervalles trop étroits** (75 % au lieu de 80 %) : une calibration conforme
  (*conformal prediction*) sur les résidus des folds précédents corrigerait la couverture.
- On prévoit au niveau rayon. Le réapprovisionnement réel se fait par article, avec des séries
  intermittentes (beaucoup de zéros). Il faudrait alors une perte Tweedie et une réconciliation
  hiérarchique.
- Pas de tuning d'hyperparamètres : il faudrait le faire sur un fold antérieur dédié pour ne pas
  sur-ajuster le backtest.

*Données : M5 Forecasting (Walmart, 2011-2016), version parquet publiée par Nixtla.*
