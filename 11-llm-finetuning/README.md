# 11 · Fine-tuning LoRA d'un petit LLM, sur CPU

> Spécialiser **Qwen2.5-0.5B-Instruct** (8 fois plus petit que le modèle du projet 10) à
> l'extraction de reçus, avec **LoRA**, sur un simple CPU. Comparaison honnête : modèle de base,
> modèle avec exemples dans le prompt (few-shot), modèle fine-tuné, et le grand modèle du projet 10,
> sur les mêmes 120 reçus de test issus de magasins jamais vus.

**Stack :** PyTorch · Hugging Face Transformers · PEFT (LoRA) · Pydantic · pandas · pytest

## Résultats

Mêmes **120 reçus de test (magasins jamais vus)** que le projet 10, même prompt, même validation,
même notation stricte. IC 95 % bootstrap entre crochets.

| | Règles (projet 10) | 0,5B de base | 0,5B + 2 exemples | **0,5B fine-tuné (LoRA)** | Qwen3-4B (projet 10) |
|---|---|---|---|---|---|
| Raison sociale | 80,8 % | 36,7 % | 47,5 % | **88,3 %** [82,5 ; 93,3] | 77,5 % |
| Adresse | 64,2 % | 9,2 % | 18,3 % | 79,2 % [71,7 ; 85,8] | **87,5 %** |
| Date | **100 %** | 50,4 % | 63,9 % | 96,6 % [93,3 ; 99,2] | 98,3 % |
| Total | 66,7 % | 56,7 % | 55,8 % | **92,5 %** [87,5 ; 96,7] | 91,7 % |
| **Les 4 champs justes** | 44,2 % | 4,2 % | 5,8 % | **64,2 %** [55,0 ; 71,7] | 63,3 % |
| JSON valide au 1er essai | (sans objet) | 84,2 % | 87,5 % | **100 %** | 100 % |
| JSON valide après nouvelles tentatives | (sans objet) | 94,2 % | 92,5 % | **100 %** | 100 % |
| Latence médiane par reçu (CPU) | < 1 ms | 5,9 s | 7,9 s | 6,1 s | 12,7 s |

![Comparaison et courbes d'apprentissage](reports/figures/finetuning.png)

**Comparaisons appariées** sur « les 4 champs justes » (mêmes reçus) :

| | Différence | IC 95 % | p |
|---|---|---|---|
| Fine-tuné − base | **+60,0 pts** | [+50,8 ; +68,3] | < 0,001 |
| Fine-tuné − few-shot | **+58,3 pts** | [+49,2 ; +66,7] | < 0,001 |
| Fine-tuné − règles | **+20,0 pts** | [+9,2 ; +30,8] | 0,001 |
| Fine-tuné − Qwen3-4B | +0,8 pt | [−9,2 ; +10,8] | 0,94 (aucune différence mesurable) |

Par champ, face au 4B : le fine-tuné est meilleur sur la raison sociale (+10,8 pts, IC [+2,5 ; +19,2])
et moins bon sur l'adresse (−8,3 pts, IC [−15,0 ; −2,5]).

**Entraînement** : 314 reçus d'entraînement, 2 époques, 80 pas d'optimisation (lots effectifs de 8),
**69 minutes sur 4 cœurs CPU**, 8,8 M paramètres entraînés sur 503 M (1,75 %), adaptateur de 45 Mo.
Perte de validation (29 reçus de dev) : 0,194 → 0,031 après l'époque 1 → 0,028 après l'époque 2.

## Démarche

1. **Même tâche, même notation que le projet 10.** Mêmes reçus SROIE, même prompt, même validation
   Pydantic avec nouvelles tentatives, mêmes 120 reçus de test. Seule la source des réponses change :
   le modèle local est enveloppé dans la même interface `chat()` que le client LLM (`infer.py`).
2. **Données d'entraînement sans fuite.** Les 314 reçus d'entraînement utilisables (sur 315) proviennent de magasins
   **absents** du test et du dev (découpage par magasin du projet 10). Sinon le modèle pourrait
   apprendre par cœur la raison sociale et l'adresse d'un magasin et paraître meilleur qu'il n'est.
3. **Perte calculée uniquement sur la réponse** (`dataset.py`) : les tokens du prompt (consignes +
   OCR) reçoivent l'étiquette -100. Le modèle apprend à produire le JSON, pas à recopier le reçu.
4. **LoRA** : des matrices de rang 16 sont ajoutées aux projections d'attention et du MLP de chaque
   couche ; les 494 M poids d'origine restent gelés. Boucle d'entraînement explicite (`train.py`) :
   AdamW, accumulation de gradients (lots effectifs de 8), échauffement puis décroissance linéaire,
   écrêtage des gradients, perte de validation sur les reçus de dev à chaque époque.
5. **Fusion de l'adaptateur** dans les poids pour l'inférence (`merge_and_unload`) : aucun surcoût de
   latence par rapport au modèle de base.
6. **Baselines** : le modèle de base sans exemple, puis avec 2 reçus d'entraînement résolus dans le
   prompt (few-shot), pour vérifier que le gain vient bien de l'entraînement et pas seulement d'un
   meilleur cadrage de la tâche.

## À retenir

- **Fine-tuner un modèle 8 fois plus petit rattrape le grand modèle** sur cette tâche étroite :
  64,2 % contre 63,3 % de reçus entièrement justes, à moitié prix en latence sur CPU. Attention, les
  deux moteurs diffèrent (PyTorch en 32 bits pour le 0,5B, llama.cpp en 4 bits pour le 4B) : l'écart
  de latence est indicatif.
- **Les exemples dans le prompt ne suffisent pas.** Avec 2 reçus résolus, le 0,5B passe de 4,2 % à
  5,8 % seulement : le gain du fine-tuning vient bien de l'entraînement, pas d'un meilleur cadrage.
- **Le fine-tuning apprend aussi les conventions d'annotation.** Le 4B perd 13 raisons sociales parce
  qu'il omet le numéro d'immatriculation que SROIE garde entre parenthèses ; le modèle fine-tuné n'en
  perd **aucune** de cette façon (analyse du projet 10, reprise dans `metrics.json`). Sans ce numéro,
  les deux font 88,3 %. Une partie du gain est donc « apprendre ce que l'annotateur attend », ce qui
  compte en production mais ne rend pas le modèle plus intelligent.
- **Un petit modèle rend la validation indispensable.** Le 0,5B de base produit un JSON invalide
  dans 16 % des cas au premier essai (total manquant 10 fois sur 19, raison sociale vide 6 fois) ; renvoyer l'erreur Pydantic au
  modèle en rattrape les deux tiers (84,2 % → 94,2 %). Il invente aussi des champs : pour un reçu
  MR D.I.Y., il répond « No. 12, Jalan Maju 3, 81100 Johor Bahru », absent du reçu.
- **Sur CPU, LoRA est réaliste** : une heure pour 2 époques sur 314 exemples, et la fusion de
  l'adaptateur dans les poids garde la latence du modèle de base (5,9 s contre 6,1 s, le modèle
  fine-tuné écrivant des adresses plus complètes).
- **La perte de validation plafonne dès l'époque 2** (0,031 → 0,028) alors que la perte
  d'entraînement continue de baisser : une troisième époque risquerait le sur-apprentissage.

## Lancer le projet

```bash
make install
make -C ../10-structured-extraction data   # reçus SROIE (si pas déjà téléchargés)
make train                                  # fine-tuning LoRA sur CPU (adaptateur dans models_cache/ft/)
make eval                                   # base, few-shot et fine-tuné sur les 120 reçus de test
make test                                   # 3 tests rapides (tokeniseur factice, pas de modèle)
```

**Publication sur le Hub Hugging Face.** L'adaptateur fait 45 Mo et se publie avec
`model.push_to_hub("<utilisateur>/qwen2.5-0.5b-sroie-lora")` après `huggingface-cli login`. Je ne
l'ai pas publié ici : cela demande un jeton d'accès personnel, que seul le propriétaire du compte peut
créer. La carte de modèle devrait reprendre les résultats ci-dessus, les données (SROIE, licence MIT)
et les limites ci-dessous.

## Structure

```
11-llm-finetuning/
├── src/ft/
│   ├── config.py     # modèle de base, hyperparamètres LoRA et d'entraînement
│   ├── dataset.py    # exemples conversationnels, perte masquée sur le prompt
│   ├── train.py      # boucle d'entraînement LoRA (CPU)
│   ├── infer.py      # modèle local avec l'interface chat() ; exemples few-shot
│   └── evaluate.py   # comparaison sur le test du projet 10, figure
├── reports/          # journal d'entraînement, métriques, figure
└── tests/
```

## Limites et pistes

- **Une seule exécution** (graine 0) : la variance d'un entraînement à l'autre n'est pas mesurée.
  Avec un GPU, répéter sur 3 à 5 graines serait la première chose à faire.
- **Hyperparamètres non optimisés** (rang 16, 2 époques, taux 2e-4, choisis a priori) : sur CPU,
  chaque essai coûte une heure. La perte de validation suggère que 2 époques suffisent.
- **Le dev sert de validation pendant l'entraînement**, mais aucun choix n'a été fait dessus après
  coup : le test n'a servi qu'une fois, pour le tableau ci-dessus.
- **Tâche étroite** : le modèle fine-tuné ne sait faire que ça, et seulement sur des reçus malaisiens.
  Le 4B reste meilleur sur les adresses et polyvalent.
- **Défaut corrigé après l'entraînement** : le nombre total de pas était compté à 79 au lieu de 80,
  si bien que le dernier pas s'est fait avec un taux d'apprentissage nul (sans effet sur les poids).
  La formule est corrigée dans `train.py`.
- **Pistes** : QLoRA sur GPU pour un modèle de 1,5 à 3B, quantification GGUF de l'adaptateur fusionné
  pour le servir avec llama.cpp (et la grammaire du projet 10), publication sur le Hub avec une carte
  de modèle.
