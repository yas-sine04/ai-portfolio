# 22 · Optimisation de l'inférence : ONNX Runtime et quantification INT8 sur CPU

> Servir sur CPU un classifieur de critiques de films (DistilCamemBERT affiné sur Allociné) plus vite,
> sans sortir d'une marge d'exactitude fixée d'avance. Quatre variantes du même modèle (PyTorch, ONNX
> Runtime FP32, INT8 dynamique, INT8 statique) à trois troncatures, choix fait sur la validation par un
> critère écrit avant les mesures. **Retenue : ONNX Runtime INT8 dynamique, 256 tokens** : p95 de 35 ms
> contre 61 ms pour PyTorch, modèle quatre fois plus léger (69 Mo contre 272), image Docker sans PyTorch.
> Sur le test, elle perd 0,27 point (95,46 % contre 95,74 %, écart apparié [−0,42 ; −0,12]) : une perte
> réelle, invisible sur la validation, mais dans la marge de 0,5 point. Trois surprises : la quantification
> statique perd 5 points, des lots de 32 critiques coûtent plus cher par critique que des requêtes une à
> une, et en INT8 dynamique la réponse pour une critique dépend des autres critiques de son lot.

**Stack :** DistilCamemBERT (Transformers, PyTorch CPU) · ONNX · ONNX Runtime (fusions de graphe,
quantification INT8 dynamique et statique) · tokenizers (Rust) · scikit-learn (TF-IDF) · FastAPI · Docker ·
matplotlib · pytest · ruff · Allociné (licence MIT)

![Exactitude de test contre latence](reports/figures/exactitude_latence.png)

*Même modèle affiné, servi de quatre façons, et la base TF-IDF. Latence p95 d'une requête à une critique
sur 4 cœurs CPU, tokenisation comprise ; exactitude sur les 20 000 critiques de test, lues une seule fois.*

## Résultats

### Données et protocole

| Partie (découpage officiel d'Allociné) | Critiques | Part de positives | Usage |
|---|---|---|---|
| Apprentissage | 160 000 | 50,4 % | 32 000 tirées au hasard pour l'affinage et la base TF-IDF |
| Validation | 20 000 | 49,0 % | 2 000 tirées au hasard : choix de la troncature, de la variante, calibration de l'INT8 statique |
| Test | 20 000 | 48,0 % | lu une fois, après le choix |

L'affinage est volontairement court : 32 000 critiques, une époque, lots de 16 (2 000 pas), 68 min sur
4 cœurs, sans GPU. Les critiques sont courtes mais très inégales. Sur la validation, elles
font en moyenne 130 tokens (médiane 95, p95 355) : 38,6 % dépassent 128 tokens, 14,1 % dépassent 256 et
0,1 % dépassent 512.

Indicateurs : exactitude, intervalle à 95 % par bootstrap, écart apparié à la référence (PyTorch FP32,
256 tokens) avec son intervalle bootstrap et le test de McNemar. La latence est mesurée de bout en bout
(tokenisation, modèle, softmax) dans un processus neuf par configuration : 30 requêtes de chauffe, puis
1 000 requêtes à une critique tirées de la validation, dans un ordre aléatoire fixe.

### Sur le test

| Configuration (256 tokens) | Exactitude [IC 95 %] | Écart à PyTorch FP32 [IC 95 %] | Décisions différentes de PyTorch | p95 (4 fils) | Taille |
|---|---|---|---|---|---|
| TF-IDF + régression logistique | 93,24 % [92,88 ; 93,58] | −2,50 pt [−2,85 ; −2,14] | 6,3 % | 1,0 ms | 13 Mo |
| PyTorch FP32 (référence) | 95,74 % [95,46 ; 96,00] | — | — | 60,6 ms | 272 Mo |
| ONNX Runtime FP32 | 95,74 % [95,46 ; 96,00] | 0 | 0 | 61,7 ms | 272 Mo |
| **ONNX Runtime INT8 dynamique (retenue)** | **95,46 % [95,18 ; 95,76]** | **−0,27 pt [−0,42 ; −0,12]** | 1,1 % | **35,2 ms** | **69 Mo** |
| ONNX Runtime INT8 statique | 90,73 % [90,33 ; 91,14] | −5,01 pt [−5,39 ; −4,61] | 8,0 % | 39,6 ms | 145 Mo |

- **La perte de l'INT8 dynamique est réelle, mais dans la marge.** 133 critiques sont bien classées par
  PyTorch et mal par l'INT8, 79 dans l'autre sens (McNemar, p = 0,0003). Sur la validation, l'écart était
  de +0,15 point [−0,30 ; +0,60] : avec 2 000 critiques, l'intervalle faisait ±0,45 point, trop large pour
  voir 0,27. Le critère portait sur la borne basse et une marge de 0,5 point ; sur le test, la borne basse
  (−0,42) la respecte encore. Une validation plus grande aurait permis d'estimer cette perte avant le test.
- **Le transformeur bat le TF-IDF de 2,5 points**, mais le TF-IDF répond en 1 ms.
- **La quantification statique confirme son échec** : 5 points de moins, 8 % de décisions changées.

### Latence

| Variante (256 tokens) | Taille | 4 fils : p50 / p95 | 4 fils : critiques/s | 1 fil : p50 / p95 | Mémoire (4 fils) |
|---|---|---|---|---|---|
| TF-IDF + régression logistique | 13 Mo | 0,5 / 1,0 ms | 1 678 | 0,5 / 0,9 ms | 359 Mo |
| PyTorch FP32 (référence) | 272 Mo | 28,1 / 60,6 ms | 30,6 | 79,1 / 178,1 ms | 903 Mo |
| ONNX Runtime FP32 | 272 Mo | 24,1 / 61,7 ms | 33,5 | 70,8 / 181,9 ms | 879 Mo |
| **ONNX Runtime INT8 dynamique** | **69 Mo** | **12,1 / 35,2 ms** | **64,6** | **21,8 / 70,8 ms** | **695 Mo** |
| ONNX Runtime INT8 statique | 145 Mo | 14,0 / 39,6 ms | 56,5 | 24,9 / 82,8 ms | 763 Mo |

![Latence par variante, 1 et 4 fils](reports/figures/latence.png)

- **ONNX Runtime FP32 n'apporte presque rien sur ce modèle** : p50 de 24 ms contre 28, p95 identique.
  Les fusions de graphe (attention, LayerNorm, GELU) ne changent pas les calculs : les logits ne diffèrent
  de ceux de PyTorch que de 6·10⁻⁶ au plus sur 64 critiques de contrôle, et les décisions sont identiques
  sur les 2 000 critiques de validation comme sur les 20 000 du test.
- **Le gain vient de l'INT8 dynamique** : les poids des couches linéaires (par canal) et la table
  d'embeddings passent en entiers 8 bits, et les activations sont quantifiées à la volée. La p95 baisse
  de 42 % sur 4 fils et de 60 % sur un fil (70,8 ms contre 178,1). La version statique ne quantifie que
  les multiplications de matrices ; sa table d'embeddings (32 005 × 768) reste en FP32, d'où ses 145 Mo.
- **L'écart entre p50 et p95 vient des critiques longues.** Pour l'INT8 dynamique, la p50 ne bouge pas
  d'une troncature à l'autre (12,1 ms à 128, 256 ou 512 tokens) ; la p95 passe de 16,5 à 35,2 puis
  57,4 ms. Tronquer à 128 tokens coûte toutefois 1,75 point d'exactitude sur la validation (voir plus bas).

### Les lots de 32 ne paient pas sur ce CPU

| Variante, 4 fils | Une critique par requête | Lots de 32 critiques |
|---|---|---|
| PyTorch FP32 | 30,6 critiques/s | 19,7 critiques/s (p95 1 714 ms par lot) |
| ONNX Runtime INT8 dynamique | 64,6 critiques/s | 27,8 critiques/s (p95 1 289 ms par lot) |
| TF-IDF | 1 678 critiques/s | 7 615 critiques/s |

Grouper les requêtes est le réflexe sur GPU. Ici, il fait baisser le débit du transformeur. Un lot est
complété jusqu'à sa plus longue critique : dans des lots de 32 critiques prises au hasard, seuls 46 % des
tokens calculés sont de vraies données, le reste est du remplissage. Même sur un seul fil, le lot fait
moins bien (5,9 critiques/s contre 10,6 pour PyTorch) : le remplissage coûte plus que ce que le lot fait
gagner. Le TF-IDF, lui, n'a pas de remplissage et gagne un facteur 4,5 en lots. Pour un service à forte charge, la piste est le regroupement
par longueur voisine, déjà utilisé à l'entraînement (`train.batches`), pas des lots aléatoires.

### Le choix, fait avant le test

Le critère est écrit dans `config.py` avant toute mesure : parmi les couples (variante, troncature), le plus
rapide (p95, une critique, 4 fils) dont l'exactitude sur la validation n'est pas inférieure à celle de la
référence de plus de 0,5 point (borne basse de l'intervalle apparié). `python -m infer_opt choisir`
l'applique et écrit `reports/choix.json` ; le test refuse de tourner sans ce fichier.

![Écart à la référence sur la validation contre latence](reports/figures/choix.png)

| Configuration (validation, 2 000 critiques) | p95 | Exactitude | Écart à la référence [IC 95 %] | Éligible |
|---|---|---|---|---|
| INT8 dynamique, 128 tokens | 16,5 ms | 93,50 % | −1,75 pt [−2,60 ; −0,85] | non |
| INT8 statique, 128 tokens | 23,6 ms | 88,30 % | −6,95 pt [−8,30 ; −5,65] | non |
| **INT8 dynamique, 256 tokens** | **35,2 ms** | **95,40 %** | **+0,15 pt [−0,30 ; +0,60]** | **oui, retenue** |
| INT8 statique, 256 tokens | 39,6 ms | 90,55 % | −4,70 pt [−5,95 ; −3,50] | non |
| PyTorch ou ONNX FP32, 128 tokens | 40,3–42,1 ms | 93,70 % | −1,55 pt [−2,30 ; −0,80] | non |
| INT8 dynamique, 512 tokens | 57,4 ms | 95,85 % | +0,60 pt [+0,05 ; +1,15] | oui |
| PyTorch FP32, 256 tokens (référence) | 60,6 ms | 95,25 % | — | oui |
| ONNX FP32, 256 tokens | 61,7 ms | 95,25 % | 0 (décisions identiques) | oui |
| INT8 statique, 512 tokens | 71,2 ms | 90,80 % | −4,45 pt [−5,70 ; −3,25] | non |
| PyTorch ou ONNX FP32, 512 tokens | 91,3–101,6 ms | 95,65 % | +0,40 pt [0,00 ; +0,80] | oui |

- **128 tokens, c'est trop court** pour toutes les variantes : 38,6 % des critiques sont coupées, et
  tout ce qui suit le 128ᵉ token est perdu.
- **512 tokens fait un peu mieux que 256** (+0,4 à +0,6 point, p = 0,05 à 0,08 au test de McNemar), alors
  que le modèle a été affiné à 256 et que seules 14 % des critiques dépassent 256 tokens. Le critère
  privilégie la latence une fois la non-infériorité acquise : 256 l'emporte, 35 ms contre 57.
- **La quantification statique échoue sur l'exactitude.** Calibrée par MinMax sur 512 critiques de
  validation, elle perd 4,7 points à 256 tokens. L'explication habituelle, non vérifiée ici : les
  activations d'un transformeur ont quelques valeurs extrêmes (Bondarenko et al., 2021), et une échelle
  min-max qui les couvre écrase toutes les autres sur peu de niveaux. Une calibration
  par centiles réduirait sans doute la perte, mais elle n'a pas été essayée : même sans aucune perte,
  l'INT8 statique (39,6 ms) resterait plus lent que l'INT8 dynamique (35,2 ms) et ne pourrait donc pas
  être retenu.

### En lot ou seule : la même critique, deux réponses

En INT8 dynamique, ONNX Runtime quantifie les activations de chaque multiplication de matrices avec une
seule échelle, calculée sur tout le tenseur, donc sur toutes les critiques du lot, remplissage compris. La
probabilité d'une critique dépend alors de ses voisines de lot. Le FP32 n'a pas ce défaut : sur 1 000
critiques de validation, seules ou en lots de 64, les probabilités sont identiques (vérification ponctuelle).

| INT8 dynamique, test (20 000 critiques) | Lots de 64 triés par longueur (évaluation) | Une critique par appel (service) |
|---|---|---|
| Exactitude | 95,46 % [95,18 ; 95,76] | 95,55 % [95,26 ; 95,84] |
| Écart à PyTorch FP32 | −0,27 pt [−0,42 ; −0,12] | −0,19 pt [−0,34 ; −0,04] |

174 critiques sur 20 000 (0,87 %) changent de décision d'un mode à l'autre ; une probabilité bouge
jusqu'à 0,86. Les deux exactitudes ne diffèrent pas significativement (+0,08 point [−0,05 ; +0,21],
p = 0,26) : le problème est la reproductibilité, pas la qualité moyenne. Une même critique, envoyée avec
d'autres, peut changer de classe. Le service calcule donc chaque critique seule, même quand une requête
en contient plusieurs : la réponse est reproductible, et puisque les lots ne font pas gagner de débit sur
ce CPU, cela ne coûte rien. Exemple réel : deux critiques envoyées dans la même requête recevaient 0,9971
et 0,0018 quand le service les traitait en un lot, et reçoivent 0,9969 et 0,0017 une à une, exactement
comme si chacune était envoyée seule.

### Le service

`make image` construit une image sans PyTorch ni transformers : ONNX Runtime, le tokeniseur Rust
(`tokenizers`) et FastAPI. `make service-check` contrôle le conteneur lancé avec 1 000 critiques de
validation, une par requête, après 30 requêtes de chauffe.

| Mesure | Valeur |
|---|---|
| Image | 598 Mo, dont 226 Mo de dépendances et 71 Mo de modèle (PyTorch CPU seul pèse 776 Mo installé) |
| Mémoire du conteneur après 1 030 requêtes | 210 Mio, contre 695 Mo pour le processus du bench, qui charge aussi transformers |
| Réponses | celles du calcul hors ligne fait une critique à la fois : 1 000 décisions sur 1 000, écart ≤ 5·10⁻⁵ (l'arrondi de l'API) |
| Latence vue du client (HTTP, connexion gardée) | p50 13,8 ms · p95 35,0 ms |
| Temps de calcul mesuré dans le service | p50 11,3 ms · p95 32,4 ms |

La latence HTTP est du même ordre que celle du bench (p95 35,2 ms). Sur cette machine partagée, trois
passes successives du contrôle ont donné une p95 côté client de 40,8, 31,9 et 35,0 ms. Des écarts de
quelques millisecondes entre configurations voisines ne sont donc pas significatifs ; le rapport de 1 à
1,7 entre l'INT8 dynamique et le FP32, si.

## Démarche

1. **Données** : le découpage officiel d'Allociné (Hugging Face, `tblard/allocine`). Un échantillon de
   32 000 critiques d'apprentissage, un échantillon de 2 000 critiques de validation pour tous les choix,
   le test entier pour la mesure finale.
2. **Référence simple** : TF-IDF (mots et bigrammes) + régression logistique, C choisi sur la validation
   (C = 32 : 92,6 %), appris en 8 s.
3. **Affinage** de DistilCamemBERT (6 couches, 68 M de paramètres) : une époque, lots de critiques de
   longueur voisine pour limiter le remplissage, 256 tokens, 68 min sur CPU. 95,25 % sur la validation.
4. **Export** ONNX (opset 17, lot et longueur dynamiques), fusions propres aux transformeurs, quantification
   INT8 dynamique (poids par canal) et statique (QDQ, calibrée sur 512 critiques de validation). Chaque
   fichier est vérifié contre PyTorch.
5. **Validation** : chaque variante à chaque troncature, écarts appariés à la référence.
6. **Latence** : 28 mesures, une par processus, machine au repos ; chaque mesure est écrite dès qu'elle
   est faite, et `bench --reprendre` reprend une série interrompue.
7. **Choix** par le critère fixé d'avance, puis **test** unique sur 20 000 critiques.
8. **Service** : image Docker sans PyTorch ni transformers (ONNX Runtime et le tokeniseur Rust), une
   critique à la fois, contrôlée contre les probabilités calculées hors ligne ; exactitude de test mesurée
   aussi dans ce mode.

## À retenir

- **Mesurer avant d'optimiser, et mesurer la queue.** ONNX Runtime FP32 seul ne change rien à la p95 ;
  le gain vient de la quantification dynamique. La p95 suit surtout la longueur des critiques.
- **Quantification dynamique et statique ne se valent pas.** Ici, la dynamique reste dans la marge
  (−0,27 point), la plus rapide et la plus petite ; la statique avec calibration MinMax perd 5 points.
- **2 000 exemples de validation ne voient pas un écart de 0,3 point.** L'intervalle apparié faisait
  ±0,45 point ; le test, dix fois plus grand, a révélé la perte. La taille de la validation se choisit
  selon la marge qu'on veut garantir.
- **La troncature est un vrai réglage d'inférence.** 128 tokens coûte 1,5 à 1,75 point ; 512 tokens fait
  un peu mieux que 256 mais coûte de 50 à 65 % de latence en plus.
- **Les lots aléatoires ne sont pas gratuits sur CPU** : plus de la moitié des calculs portent sur du
  remplissage.
- **En INT8 dynamique, le lot change la réponse.** Une critique sur 115 change de classe selon ses
  voisines de lot. Un service reproductible calcule chaque critique seule, et le vérifie par un test.
- **Le transformeur bat le TF-IDF de 2,5 points, pour une latence 35 fois plus grande.** À
  1 ms par critique, la base reste une option sérieuse quand le volume est énorme et l'exactitude moins
  critique.
- **Choisir sur la validation, avec un critère écrit avant.** Le test est lu une fois ; c'est le code qui
  désigne la configuration servie.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate
make install       # PyTorch CPU, puis le paquet
make data          # Allociné : 3 fichiers Parquet (Hugging Face, licence MIT)
make baseline      # TF-IDF, 10 s
make train         # affinage, environ 70 min sur 4 cœurs
make export        # ONNX, INT8 dynamique et statique, 2 min
make validation    # 13 configurations sur 2 000 critiques, 11 min
make bench         # 28 mesures de latence, environ 1 h (machine au repos)
make choice        # écrit reports/choix.json
make test-final    # lecture unique du test, 35 min
make test-service  # la configuration retenue, une critique par appel, 5 min
make figures
make image serve   # http://127.0.0.1:8000/docs
make service-check # dans un autre terminal : réponses et latence HTTP du service lancé
make test          # 11 tests hors ligne, sur un minuscule CamemBERT aléatoire
```

## Structure

```
22-inference-optimization/
├── src/infer_opt/
│   ├── data.py         # découpage officiel, échantillons d'apprentissage et de validation
│   ├── baseline.py     # TF-IDF + régression logistique
│   ├── train.py        # affinage sur CPU, lots de longueur voisine
│   ├── export.py       # ONNX, fusions, INT8 dynamique et statique, vérification, contexte de l'image
│   ├── evaluate.py     # validation (variantes × troncatures) et test final
│   ├── bench.py        # latence de bout en bout, un processus par mesure, reprise
│   ├── choice.py       # critère de choix appliqué avant le test
│   ├── stats.py        # bootstrap, écart apparié, McNemar
│   ├── service.py      # service FastAPI : ONNX Runtime + tokenizers, sans PyTorch, une critique à la fois
│   ├── servicecheck.py # contrôle du service lancé : réponses contre le hors-ligne, latence HTTP
│   ├── figures.py
│   └── cli.py          # python -m infer_opt <commande> (une par cible du Makefile)
├── serving/            # Dockerfile et dépendances de l'image
├── tests/              # modèle minuscule, export, choix, reprise du bench, service
├── reports/            # JSON et journaux de chaque étape, figures
└── scripts/get_data.sh
```

## Limites et pistes

- **Une seule machine** (4 cœurs, sans GPU, partagée) : les latences absolues ne se transposent pas ; les
  rapports entre variantes sont plus solides. Pas de mesure sur GPU, où les options seraient autres (FP16,
  TensorRT) et les conclusions sans doute différentes.
- **Latence mesurée une requête à la fois**, sans concurrence. Un service chargé ajouterait de l'attente.
- **Quantification statique calibrée par MinMax seulement.** Centiles, entropie, ou quantification des
  seules couches robustes resteraient à essayer sur la validation.
- **Pas de distillation ni d'élagage** : d'autres leviers, qui changent le modèle et exigent de le
  réentraîner.
- **Affinage sur 32 000 critiques sur 160 000**, imposé par le temps de calcul sur CPU ; plus de données
  amélioreraient sans doute toutes les variantes.
- **Troncature par la fin** : on garde le début de la critique. Garder le début et la fin pourrait
  récupérer une partie des points perdus à 128 tokens.
