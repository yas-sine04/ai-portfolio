# 15 · Détection d'EPI sur chantier (YOLO11)

> Un détecteur de casques, gilets, têtes nues et torses sans gilet, fine-tuné sur CPU à partir de
> YOLO11n, qui repère les images de chantier en infraction et produit des images, vidéos annotées et un
> rapport de conformité JSON. Évalué sur un test jamais utilisé pour un choix, avec intervalles de
> confiance, une référence sans entraînement et une ablation de l'augmentation de données.

**Stack :** Python · Ultralytics YOLO11 · PyTorch (CPU) · OpenCV · NumPy · Matplotlib · pytest

## Résultats

**Jeu de données** : *construction-safety* de Roboflow 100 (CC BY 4.0), découpage officiel.

- **Images** : 997 en entraînement, 119 en validation, 90 en test.
- **Classes** : 5 (casque, sans casque, sans gilet, personne, gilet).
- **Déséquilibre** : la classe « sans casque » ne compte que 94 boîtes d'entraînement, contre 2 116
  casques.

**Détection sur les 90 images de test** (623 boîtes), modèle retenu sur la validation :

| Classe | Boîtes test | AP50 [IC 95 %] | AP50-95 |
|---|---|---|---|
| casque | 195 | **91,7** [87,9 ; 95,5] | 50,2 |
| personne | 214 | **88,9** [83,4 ; 94,5] | 55,3 |
| gilet | 129 | **80,3** [69,4 ; 91,4] | 44,5 |
| sans gilet | 61 | 63,7 [48,2 ; 80,1] | 30,7 |
| sans casque | 24 | 61,6 [52,4 ; 77,2] | 22,7 |
| **mAP** | 623 | **77,2** [72,3 ; 84,0] | **40,7** |

![AP50 par classe](reports/figures/ap_par_classe.png)

Lecture des chiffres :

- **Deux calculs concordants.** L'AP50 est recalculée par mon propre code (appariement IoU ≥ 0,5,
  AP « toutes les valeurs de rappel »), avec un IC bootstrap sur les images. Ultralytics donne
  77,4 % de mAP50, contre 77,2 % pour mon calcul.
- **Classes rares plus faibles.** Les deux classes d'infraction, qui sont aussi les plus utiles, sont
  aussi les plus rares, et leurs intervalles sont larges.
- **Référence sans entraînement** : YOLO11n pré-entraîné sur COCO, dont seule la classe « personne » est
  comparable. Il obtient 84,5 % d'AP50 sur les personnes, contre 88,9 % après fine-tuning.
  - Écart apparié : +4,4 points, IC [0,0 ; 8,6], p = 0,05 (bootstrap apparié).
  - Le gain sur les personnes est donc modeste et à la limite de la significativité.
  - L'apport réel du fine-tuning, ce sont les quatre classes d'EPI, que COCO ne connaît pas.
- **Ablation de l'augmentation** : même entraînement sans mosaïque, couleurs, retournements ni
  changements d'échelle.
  - mAP50 test : 71,2 % [66,6 ; 78,1].
  - Écart apparié : +5,6 points pour le modèle avec augmentation, IC [3,2 ; 9,0], p < 0,002.
  - Sans augmentation, le modèle sur-apprend : sa perte d'entraînement s'effondre pendant que celle de
    validation stagne (figure plus bas).

**Repérer les images en infraction** (l'image contient-elle au moins une tête nue, ou un torse sans
gilet, annotés ?). Le seuil de décision est fixé sur la validation (F1 maximal), puis appliqué tel quel
au test.

| Infraction (images positives / 90) | Méthode | Précision | Rappel | F1 [IC 95 %] | AP image |
|---|---|---|---|---|---|
| casque (11) | **détection directe** de la classe « sans casque » | **100 %** | **82 %** | **0,90** [0,71 ; 1,00] | 0,92 |
| casque (11) | règle : personne sans casque détecté dans la zone de la tête | 83 % | 45 % | 0,59 [0,22 ; 0,84] | 0,72 |
| gilet (31) | **détection directe** de la classe « sans gilet » | **74 %** | **84 %** | **0,79** [0,67 ; 0,89] | 0,88 |
| gilet (31) | règle : personne sans gilet détecté dans la zone du torse | 59 % | 74 % | 0,66 [0,52 ; 0,78] | 0,62 |

![Conformité au niveau image](reports/figures/conformite_images.png)

- **Hypothèse de départ réfutée.** Je m'attendais à ce que la règle gagne, parce qu'elle s'appuie sur
  des classes fréquentes (personne, casque) plutôt que sur la classe rare « sans casque ». C'est
  l'inverse : la détection directe l'emporte pour les deux infractions.
- **Cause : des annotations incomplètes.** Au moins 12,5 % des personnes d'entraînement n'ont aucune
  annotation au niveau de la tête. Dans un échantillon de 12 cas regardés, 10 portaient un casque
  visible mais non annoté (jugement de Claude, assistant IA, détaillé dans
  [`reports/verification_visuelle.md`](reports/verification_visuelle.md)). Le modèle apprend donc que
  certains casques sont du « fond », et la règle crie à l'infraction.
- **L'union des deux méthodes n'apporte rien.** Elle prend le maximum de deux scores non calibrés : les
  scores de la règle sont plus élevés, et avec le seuil choisi sur la validation, l'union prend
  exactement les mêmes décisions que la règle.

**Latence** : sur 4 cœurs CPU, image 640 × 640 avec pré- et post-traitement, le modèle met 54 ms par
image en médiane (p90 : 58 ms). Sur une vidéo, le traitement complet tourne à 15 images par seconde
(décodage, détection, dessin et encodage compris).

![Exemples sur le test](reports/figures/exemples_test.jpg)

*Exemples de test (seuils de la validation).*

- **Couleurs des personnes** : vert = conforme, rouge = infraction détectée, orange = équipement non vu
  (à vérifier).
- **Deux salles de classe font partie du test** : le jeu annote toute tête nue en « sans casque », même
  hors chantier.
- **Une fausse alarme** est visible en bas à droite : « sans gilet » sur un dessin d'immeuble.

## Démarche

1. **Audit des données avant tout entraînement.**
   - **Comptage des boîtes par classe et par découpage** : la classe « sans casque » ne compte que
     94 boîtes d'entraînement, 11 de validation et 24 de test.
   - **Vérification des lacunes d'annotation** : comptage des personnes sans casque ni tête nue
     annotés, puis contrôle visuel d'un échantillon tiré au hasard.
2. **Fine-tuning de YOLO11n** pré-entraîné sur COCO.
   - **Réglages** : 30 époques, images 640 px, lots de 16, graine fixée, mode déterministe.
   - **Durée sur CPU** : 109 min avec augmentation, 100 min sans.
   - **Deux entraînements toutes choses égales** : augmentation par défaut d'Ultralytics, ou aucune.
3. **Choix du modèle sur la validation uniquement**, à l'époque de meilleure mAP50-95 : 50,1 % avec
   augmentation (époque 26) contre 42,1 % sans (époque 18). Le test n'a été lu qu'une fois, pour le
   modèle retenu, avec l'autre en ablation.

   ![Courbes d'entraînement](reports/figures/courbes_entrainement.png)
4. **Évaluation indépendante d'Ultralytics** (`metrics.py`).
   - Appariement glouton par confiance décroissante, AP sur toutes les valeurs de rappel.
   - IC 95 % par bootstrap sur les images (1 000 tirages).
   - Bootstrap **apparié** pour comparer deux modèles sur les mêmes images.
   - Le calcul est validé par des tests unitaires et par l'écart de 0,1 point avec Ultralytics.
5. **Conformité** (`compliance.py`).
   - **Zones de la personne** : la tête correspond aux 30 % supérieurs de la boîte personne, le torse à
     la bande de 15 % à 70 % de sa hauteur.
   - **Trois façons de scorer une image** : directe, règle, union.
   - **Seuils** choisis sur la validation, F1 calculé au niveau image avec IC bootstrap.
6. **Outil utilisable** (`predict.py`).
   - **Entrées** : une image, un dossier ou une vidéo.
   - **Sorties** : fichiers annotés et `rapport.json` avec le statut de chaque personne (conforme,
     infraction, à vérifier).
   - **Seuils** : ce sont ceux de la validation, lus dans `reports/evaluation.json`.
   - **Démo vidéo** : testée sur une **vidéo synthétique** que j'ai fabriquée en enchaînant 30 images du
     test (5 trames chacune, 10 i/s), car le jeu ne contient pas de vidéo. Le modèle signale 13 images
     sur 30 en infraction, pour 10 en infraction selon la vérité terrain ; 13 autres sont « à vérifier ».

     ![Trames de la vidéo synthétique annotée](reports/figures/demo_video_synthetique.jpg)

## À retenir

- **Un détecteur générique pré-entraîné sert de référence honnête.** Sur la seule classe comparable
  (personne), le fine-tuning n'ajoute que 4 points ; tout l'intérêt est dans les classes métier.
- **L'augmentation de données est le réglage qui compte le plus sur un petit jeu** : +5,6 points de
  mAP50 (IC [3,2 ; 9,0]). Sans elle, la validation plafonne dès l'époque 8 environ pendant que la perte d'entraînement continue de chuter.
- **Une règle « intelligente » peut perdre contre la détection directe** quand les annotations sont
  lacunaires. Il faut regarder les données avant d'en conclure quoi que ce soit.
- **Combiner deux scores non calibrés par un maximum ne marche pas** : la méthode « union » se réduit à
  la règle.
- **Choisir les seuils sur la validation et lire le test une seule fois** : sur 90 images, avec 11 images
  en infraction casque, les intervalles de confiance sont larges (F1 entre 0,71 et 1,00).

## Lancer le projet

```bash
pip install -r requirements.txt && pip install -e ".[dev]"
make data            # télécharge construction-safety (Roboflow 100, CC BY 4.0, ≈ 1 200 images)
make test            # 10 tests (métriques, conformité)
```

```bash
# Utiliser le modèle fourni (models/ppe_yolo11n.pt, 5,5 Mo)
ppe-detect photo_chantier.jpg --sortie sorties/
ppe-detect dossier_photos/ --sortie sorties/
ppe-detect video.mp4 --sortie sorties/ --tous-les 2     # une image sur deux
```

```bash
# Reproduire les résultats (≈ 3 h 30 sur 4 cœurs CPU)
make train           # avec augmentation (≈ 1 h 50)
make train-sans-aug  # ablation (≈ 1 h 40)
make evaluate        # test : détection, référence COCO, conformité, latence, figures
```

Mettre `YOLO_OFFLINE=1` évite qu'Ultralytics tente de contacter internet ; les poids COCO sont attendus
dans `../models_cache/`.

## Structure

```
15-object-detection/
├── src/ppe/
│   ├── config.py       # chemins, classes, noms français
│   ├── data.py         # data.yaml Ultralytics, lecture des étiquettes YOLO
│   ├── train.py        # fine-tuning avec ou sans augmentation
│   ├── metrics.py      # AP50 recalculée, bootstrap, bootstrap apparié
│   ├── compliance.py   # zones tête / torse, scores d'infraction, statut par personne
│   ├── audit.py        # lacunes d'annotation + planche de vérification visuelle
│   ├── evaluate.py     # test : détection, ablation, référence COCO, conformité, latence
│   ├── figures.py      # figures du rapport
│   └── predict.py      # CLI ppe-detect : image, dossier, vidéo → annotations + rapport JSON
├── tests/              # métriques et conformité sur des cas construits
├── models/ppe_yolo11n.pt
├── reports/
│   ├── evaluation.json
│   ├── entrainement_*.csv / .json   # métriques par époque des deux entraînements
│   ├── verification_visuelle.md
│   └── figures/
├── scripts/get_data.sh
├── Makefile · requirements.txt · pyproject.toml
```

## Limites et pistes

- **Test petit** : 90 images, dont 11 en infraction casque, d'où des intervalles larges. Il faudrait un
  second jeu de test, d'une autre source, pour mesurer la robustesse hors distribution.
- **Annotations lacunaires et définition large de l'infraction** : casques non annotés, et têtes nues
  hors chantier (salles de classe) comptées comme infractions. Une ré-annotation partielle du test
  rendrait la mesure plus fiable.
- **Les vérifications visuelles sont celles d'un assistant IA, pas d'un annotateur humain.**
- **Pas de vraie vidéo de chantier** : la démo vidéo est synthétique, et la conformité est jugée image
  par image, sans suivi des personnes (un tracker de type ByteTrack lisserait les alertes).
- **Pistes** :
  - YOLO11s ou une résolution plus haute pour les petites têtes ;
  - plus d'époques avec augmentation (la mAP50-95 de validation progresse encore légèrement à l'époque 30) ;
  - combinaison apprise des scores directe/règle (régression logistique sur la validation) au lieu
    du maximum ;
  - export ONNX/OpenVINO pour la latence.
- **Licences** : le jeu de données est sous CC BY 4.0 (Roboflow 100). Les poids YOLO11 et Ultralytics
  sont sous AGPL-3.0, ce qui concerne aussi le modèle fine-tuné fourni.
