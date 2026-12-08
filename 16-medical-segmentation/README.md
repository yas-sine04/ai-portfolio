# 16 · Segmentation de polypes en coloscopie (U-Net)

> Deux U-Net entraînés sur CPU pour délimiter les polypes, pixel par pixel, dans des images de
> coloscopie (Kvasir-SEG). Un encodeur pré-entraîné sur ImageNet est comparé à un U-Net appris de zéro et
> à une référence naïve. L'évaluation se fait à la résolution d'origine, avec des IC bootstrap, des tests
> appariés, une analyse par taille de polype et une vérification des quasi-doublons entre entraînement et
> test.

**Stack :** Python · PyTorch · torchvision (ResNet18 ImageNet) · NumPy · SciPy · Matplotlib · Jupyter ·
pytest

## Résultats

**Jeu de données.** Kvasir-SEG : 1 000 images de coloscopie de tailles variables, avec un masque de polype
par image (Simula Research Laboratory, usage recherche et enseignement). Le découpage aléatoire est figé
(graine 0, `data/split.json`) : 700 images d'entraînement, 150 de validation et 150 de test.

**Test** : 150 images, Dice et IoU par image à la **résolution d'origine**, seuil de probabilité choisi sur
la validation pour chaque méthode.

| Méthode | Dice moyen [IC 95 %] | Dice médian | IoU moyen | Images à Dice < 0,5 | Paramètres |
|---|---|---|---|---|---|
| Masque moyen (référence) | 0,401 [0,366 ; 0,436] | 0,400 | 0,276 | 95 / 150 | — |
| U-Net sans pré-entraînement | 0,820 [0,781 ; 0,857] | 0,911 | 0,745 | 16 / 150 | 3,4 M |
| **U-Net + encodeur ResNet18 ImageNet** | **0,870** [0,839 ; 0,899] | **0,946** | **0,805** | **9 / 150** | 14,3 M |

![Dice par image](reports/figures/dice_par_image.png)

- **La référence naïve** prédit, partout, la moyenne des masques d'entraînement (« où sont les polypes en
  général »). Elle montre ce qu'apporte vraiment l'image : +0,42 de Dice pour le U-Net.
- **Le pré-entraînement ImageNet apporte +0,050 de Dice** (IC [0,024 ; 0,078], Wilcoxon apparié
  p = 1,6 × 10⁻⁶). Il est meilleur sur 99 images de test sur 150.
- **Il apprend aussi plus vite.** Il dépasse 0,80 de Dice de validation dès l'époque 6 (époque 25 pour le
  U-Net). Son entraînement est plus court : 91 min contre 137 min.
  - Le U-Net de zéro est pourtant 4 fois plus petit, mais il calcule ses premières convolutions en
    pleine résolution.
  - L'encodeur ResNet, lui, divise la résolution par 4 dès son entrée.
- **Quasi-doublons.** Kvasir-SEG contient plusieurs images d'un même examen, prises à quelques secondes
  d'écart, et le découpage aléatoire peut en placer de part et d'autre de la frontière
  entraînement/test. Une empreinte perceptuelle (dHash 256 bits) trouve **2 images de test** dont une
  image d'entraînement est un quasi-doublon. Sans elles, les scores sont inchangés (Dice 0,869 et 0,819).
  Le seuil de 35 bits a été vérifié visuellement par Claude (assistant IA) : 1 et 33 bits sont des
  doublons, 37 et 43 n'en sont pas ([planche](reports/figures/quasi_doublons.jpg)).
- **Latence** : 48 ms par image en 256 × 256 sur 4 cœurs CPU pour le ResNet18-U-Net, 66 ms pour le U-Net.

**Par taille de polype** (terciles de surface, 50 images chacun) :

| Surface du polype | Masque moyen | U-Net | ResNet18-U-Net |
|---|---|---|---|
| petits (≤ 7,6 % de l'image) | 0,201 | 0,755 | **0,831** |
| moyens (≤ 15,9 %) | 0,428 | 0,887 | **0,892** |
| grands (≤ 81,2 %) | 0,573 | 0,818 | **0,886** |

![Dice par taille](reports/figures/dice_par_taille.png)

Les petits polypes sont les plus difficiles, et c'est là que le pré-entraînement aide le plus
(+0,08).

![Exemples de test](reports/figures/exemples_test.png)

**Les 5 pires images du meilleur modèle**, regardées une par une dans le notebook. Ces lectures sont celles
de Claude (assistant IA), pas d'un gastro-entérologue.

| Dice | Ce qu'on voit |
|---|---|
| 0,00 | Polype presque entièrement caché par l'encart noir en bas à gauche de l'image : le masque n'en garde qu'une fine bande. |
| 0,00 | Deux petits polypes (< 1 % de l'image) ; la prédiction est sur une autre zone. |
| 0,00 | Polype plat en bas à droite, contre l'encart ; le modèle s'allume sur une zone sombre ailleurs dans l'image. |
| 0,20 | Lésion plane aux contours flous ; le modèle segmente surtout une bulle ronde à côté. |
| 0,29 | Grand polype lobulé ; seule sa partie centrale est trouvée. |

## Démarche

1. **Exploration et découpage.**
   - 1 000 images de tailles variables, avec des masques JPEG binarisés à 127 (la compression floute les
     bords).
   - Découpage aléatoire figé et versionné ; la validation sert à choisir l'époque et le seuil, le test
     n'est lu qu'à la fin.
2. **Prétraitement.** Redimensionnement en 256 × 256, mis en cache une fois. La prédiction est remise à la
   taille d'origine pour l'évaluation : le score est celui qu'on obtiendrait en vrai, pas celui de la basse
   résolution.
3. **Deux architectures** (`model.py`).
   - **U-Net d'origine réduit** (32 → 256 canaux), appris de zéro.
   - **U-Net à encodeur ResNet18** pré-entraîné sur ImageNet (torchvision), avec un décodeur U-Net à
     connexions de saut.
4. **Entraînement sur CPU** (`train.py`), identique pour les deux modèles.
   - Perte BCE + Dice, AdamW, taux d'apprentissage *one-cycle*, 40 époques, lots de 8.
   - Augmentations adaptées à l'endoscopie : retournements, rotations de 90°, luminosité et contraste
     légers. Pas de déformation de couleur forte, car la couleur est informative.
   - Époque retenue sur le Dice de validation : 33 pour le ResNet18-U-Net (0,878), 31 pour le U-Net
     (0,819).

   ![Courbes d'apprentissage](reports/figures/courbes_apprentissage.png)
5. **Évaluation** (`evaluate.py`).
   - Dice et IoU par image, IC bootstrap (5 000 tirages), tests de Wilcoxon appariés.
   - Seuil de probabilité choisi sur la validation : 0,6 pour le ResNet18-U-Net, 0,2 pour le U-Net.
   - Analyse par taille et test de sensibilité aux quasi-doublons.
6. **Notebook d'analyse** (`notebooks/analyse.ipynb`), exécuté et versionné avec ses sorties : tableau,
   lien taille/qualité (corrélation log-surface/Dice = 0,19), pires cas, sensibilité au seuil. Il relit
   les sorties de l'évaluation et ne réentraîne rien.

## À retenir

- **Le pré-entraînement compte, même pour des images médicales éloignées d'ImageNet** : +0,05 de Dice,
  significatif, et surtout sur les petits polypes.
- **Une référence naïve situe le résultat** : un Dice de 0,40 s'obtient sans regarder l'image ; le vrai
  apport du modèle est l'écart avec ce chiffre.
- **Évaluer à la résolution d'origine et choisir le seuil sur la validation** : sinon le score affiché
  n'est pas celui qu'on obtiendrait en usage réel.
- **Vérifier les fuites entre entraînement et test**, surtout sur des données issues de vidéos. Ici,
  l'effet mesuré est nul, mais il fallait le mesurer.
- **Regarder les échecs** : plusieurs des pires cas viennent d'un polype caché par l'encart de l'image, pas
  d'une erreur « bête » du modèle.

## Lancer le projet

```bash
pip install -r requirements.txt && pip install -e ".[dev]"
make data        # Kvasir-SEG (≈ 1 000 images, usage recherche et enseignement)
make test        # 6 tests (Dice/IoU, pertes, augmentations, quasi-doublons, architectures)
```

```bash
make train       # ≈ 3 h 50 sur 4 cœurs CPU (poids dans models/, non versionnés : 57 Mo et 13 Mo)
make evaluate    # test à la résolution d'origine, rapport JSON, scores par image, figures
make notebook    # réexécute l'analyse
```

## Structure

```
16-medical-segmentation/
├── src/polyp/
│   ├── config.py      # chemins, taille 256, graine, tailles de validation et de test
│   ├── data.py        # découpage, cache 256 px, dataset augmenté, quasi-doublons (dHash)
│   ├── model.py       # U-Net et ResNet18-U-Net
│   ├── train.py       # BCE + Dice, AdamW, one-cycle, sélection sur la validation
│   ├── evaluate.py    # Dice/IoU à la résolution d'origine, IC, Wilcoxon, tailles, doublons
│   └── figures.py
├── notebooks/analyse.ipynb
├── data/split.json
├── models/*_history.json      # courbes d'entraînement (les poids .pt ne sont pas versionnés)
├── reports/
│   ├── evaluation.json
│   ├── scores_par_image.npz
│   └── figures/
├── tests/test_polyp.py
├── scripts/get_data.sh
├── Makefile · requirements.txt · pyproject.toml
```

## Limites et pistes

- **Pas d'identifiant de patient dans Kvasir-SEG.** Le découpage est fait par image. dHash ne repère que les
  doublons quasi identiques : deux images d'un même polype sous un autre angle peuvent rester de part et
  d'autre de la frontière. Un test sur une autre base (CVC-ClinicDB, autre centre et autre matériel)
  mesurerait la vraie généralisation.
- **Une seule graine par modèle.** L'écart de 0,05 est significatif sur les images de test, mais la
  variabilité d'un entraînement à l'autre n'est pas mesurée.
- **Les lectures visuelles des échecs ne remplacent pas un avis médical.** Ce projet est un exercice
  technique, pas un dispositif médical.
- **Pistes** :
  - encodeur plus fort (ResNet34, EfficientNet) ou résolution 352 px ;
  - augmentation au test (moyenne sur les retournements) ;
  - perte focalisée sur les petits objets ;
  - masquer l'encart noir à l'entraînement et à l'évaluation ;
  - export ONNX pour la vidéo en temps réel.
