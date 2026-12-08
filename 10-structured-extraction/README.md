# 10 · Extraction structurée de reçus avec un LLM

> Transformer le texte OCR de reçus de caisse en **JSON validé** (raison sociale, adresse, date,
> total), avec un schéma Pydantic comme contrat, des nouvelles tentatives guidées par les erreurs
> de validation et du **décodage contraint par grammaire**. Comparaison chiffrée avec une baseline
> par règles, sur des magasins jamais vus.

**Stack :** Python · Pydantic v2 · llama.cpp (Qwen3-4B, JSON Schema → grammaire) · pandas · pytest

## Résultats

Évaluation finale sur **120 reçus de test, issus de 75 magasins absents du dev et du train**.
Correspondance exacte après normalisation ; IC 95 % bootstrap entre crochets.

| Champ | Règles (regex) | LLM : prompt + validation | LLM : grammaire + validation |
|---|---|---|---|
| Raison sociale | **80,8 %** [73,3 ; 87,5] | 77,5 % [70,0 ; 85,0] | 77,5 % [70,0 ; 85,0] |
| Adresse | 64,2 % [55,0 ; 72,5] | **87,5 %** [81,7 ; 93,3] | **87,5 %** [81,7 ; 93,3] |
| Date (119 reçus datés) | **100 %** | 98,3 % [95,8 ; 100] | 98,3 % [95,8 ; 100] |
| Total | 66,7 % [58,3 ; 75,0] | **91,7 %** [85,8 ; 95,8] | **91,7 %** [85,8 ; 95,8] |
| **Les 4 champs justes** | 44,2 % [35,0 ; 53,3] | **63,3 %** [54,2 ; 71,7] | **63,3 %** [54,2 ; 71,7] |
| JSON valide au 1er essai | (sans objet) | 100 % | 100 % |
| Latence médiane par reçu (CPU) | < 1 ms | 12,9 s | 12,7 s |

![Exactitude par champ](reports/figures/extraction.png)

**Comparaison appariée LLM − règles** (mêmes reçus, bootstrap de la différence) :

| Champ | Différence | IC 95 % | p |
|---|---|---|---|
| Les 4 champs justes | **+19,2 pts** | [+8,3 ; +30,0] | 0,001 |
| Adresse | +23,3 pts | [+14,2 ; +33,3] | < 0,001 |
| Total | +25,0 pts | [+15,0 ; +35,0] | < 0,001 |
| Raison sociale | −3,3 pts | [−12,5 ; +5,8] | 0,51 (non significatif) |
| Date | −1,7 pt | [−4,2 ; 0,0] | 0,26 (non significatif) |

**Analyse des erreurs** (`python -m extract.errors`, diagnostic qui ne change pas la notation) :
- **Raison sociale** : 13 des 27 erreurs du LLM viennent seulement du numéro d'immatriculation que
  la vérité terrain SROIE garde parfois entre parenthèses (« AEON CO. (M) BHD. (126926-H) ») et que
  le modèle omet. Sans ce numéro, le LLM atteint 88,3 %, contre 80,8 % pour les règles (aucune de
  leurs 23 erreurs n'est de ce type).
- **Total** : 3 des 10 erreurs du LLM sont des écarts d'arrondi de quelques centimes (arrondi
  malaisien aux 5 sen : 26,80 lu au lieu de 26,82). Les règles se trompent 40 fois, dont 7 arrondis ;
  le reste vient surtout d'un montant voisin pris pour le total : somme remise en espèces (10,00 au
  lieu de 5,30), total avant remise (84,00 au lieu de 83,00), ligne de TVA (0,42 au lieu de 7,50).
- Quelques vérités terrain semblent fausses : deux reçus « GOGIANT ENGINEERING » étiquetés
  « PERNIAGAAN ZHENG HUI ». Elles sont gardées telles quelles, sans correction après coup.

## Démarche

1. **Données : SROIE** (ICDAR 2019, reçus de caisse malaisiens), version publiée sous licence MIT
   avec l'OCR ligne par ligne (`arvindrajan92/sroie_document_understanding`, 652 reçus). Chaque
   ligne OCR porte une étiquette (`company`, `address`, `date`, `total`…). La **vérité terrain est
   reconstruite à partir des étiquettes**, et les méthodes ne voient que le texte brut, sans étiquette.
   Les dates sont normalisées en ISO (convention jour/mois malaisienne) et les montants en nombres.
2. **Découpage sans fuite, par magasin.** Plusieurs reçus viennent du même magasin (jusqu'à 44 pour
   une boulangerie industrielle). Les reçus d'un magasin tombent tous dans la même partie :
   **dev** (30 reçus, mise au point des règles ; le prompt a été vérifié sur 5 d'entre eux), **test** (120 reçus, 75 magasins,
   au plus 3 reçus par magasin pour qu'aucune enseigne ne domine) et **train** (315 reçus, utilisés
   par le projet 11 pour le fine-tuning). Aucun magasin du test n'apparaît en train ou en dev.
3. **Le schéma comme contrat** (`schema.py`) : types stricts, clés inattendues interdites, montant
   positif avec 2 décimales, date plausible (2000-2030 : attrape les inversions jour/mois/année).
4. **Trois méthodes, même notation** :
   - **Règles** : expressions régulières et heuristiques de mise en page (mots-clés « SDN BHD »,
     « JALAN », plus grand montant d'une ligne « TOTAL » hors espèces et rendu). Mises au point
     sur dev uniquement.
   - **LLM + validation** : consignes et exemple de format dans le prompt ; la sortie est validée par
     Pydantic et, en cas d'erreur, le message d'erreur est renvoyé au modèle (au plus 2 nouvelles
     tentatives).
   - **LLM + grammaire + validation** : même prompt, mais le serveur dérive une grammaire du JSON
     Schema et **contraint le décodage** : la sortie est un JSON syntaxiquement valide par
     construction. La validation sémantique (Pydantic) reste active.
5. **Notation stricte** : correspondance exacte après normalisation (majuscules, ponctuation et
   espaces ignorés) pour les textes, égalité de date ISO, montant au centime près. La similarité de
   caractères est aussi rapportée pour les textes, car un écart d'un caractère compte comme une erreur.

## À retenir

- **Le LLM gagne là où la mise en page varie** : adresses sur plusieurs lignes, total parmi
  sous-total, taxes, espèces et rendu. Les règles restent **imbattables sur la date** (format
  régulier) et à égalité sur la raison sociale. Elles sont surtout instantanées : 13 s par reçu
  pour le LLM sur CPU, c'est le prix des +19 points.
- **La grammaire n'a rien changé ici, et c'est un résultat.** Avec un prompt qui donne le format et
  un exemple, Qwen3-4B produit un JSON valide pour **120 reçus sur 120 dès le premier essai** ; les
  prédictions avec et sans grammaire sont **identiques champ par champ** sur les 120 reçus. Une requête de contrôle
  confirme que la grammaire est bien appliquée : on demande une phrase de bienvenue, le serveur
  renvoie quand même un JSON conforme au schéma. La grammaire est donc une **garantie** (aucune
  sortie mal formée possible), pas un gain de précision. Le projet 11 montre le cas où elle compte :
  un modèle plus petit.
- **La validation porte sur le sens, pas seulement la syntaxe.** La grammaire assure un JSON bien
  formé, Pydantic vérifie le reste (date plausible, montant positif à 2 décimales, pas de clé en
  trop). Sur ce test, aucune nouvelle tentative n'a été nécessaire ; le mécanisme (message d'erreur
  renvoyé au modèle) est couvert par les tests.
- **Une métrique stricte cache des erreurs « de convention »** : la moitié des erreurs de raison
  sociale du LLM tient à un numéro d'immatriculation. Regarder les erreurs une par une évite de
  conclure trop vite que les règles font mieux sur ce champ.
- **Découper par magasin est indispensable** : un même magasin peut avoir 44 reçus quasi identiques.
  Un découpage aléatoire mettrait les mêmes en-têtes en dev et en test, ce qui flatterait les règles
  ajustées à la main autant que le LLM.

## Lancer le projet

```bash
make install
make data                         # télécharge SROIE (217 Mo) avec le reste des données
make -C ../07-rag-chatbot llm     # serveur LLM local (llama.cpp + Qwen3-4B)
make eval-dev                     # mise au point sur les 30 reçus de dev
make eval                         # évaluation finale sur les 120 reçus de test
make test                         # 11 tests, sans LLM
python -m extract.errors          # analyse des erreurs du test

# Extraire un reçu
python -m extract.cli mon_recu.txt                 # LLM + grammaire (défaut)
python -m extract.cli mon_recu.txt --mode rules    # règles, sans LLM
```

## Structure

```
10-structured-extraction/
├── src/extract/
│   ├── data.py         # chargement SROIE, vérité terrain depuis les étiquettes, découpage par magasin
│   ├── schema.py       # schéma Pydantic + JSON Schema pour le décodage contraint
│   ├── baseline.py     # règles (regex, heuristiques de mise en page)
│   ├── llm_extract.py  # extraction LLM : prompt, validation, nouvelles tentatives, grammaire
│   ├── normalize.py    # comparaison champ par champ
│   ├── evaluate.py     # évaluation, intervalles bootstrap, comparaisons appariées, figure
│   ├── errors.py       # analyse des erreurs (numéros d'immatriculation, arrondis)
│   └── cli.py          # extraction d'un fichier en ligne de commande
├── data/predictions/   # prédictions en cache (reprenables)
├── reports/            # métriques et figure
└── tests/              # 11 tests (LLM scripté, pas de réseau)
```

## Limites et pistes

- **Modèle et matériel** : Qwen3-4B quantifié en 4 bits, sur CPU. Un modèle plus grand ou un GPU
  changerait l'équilibre entre précision et latence ; un modèle de vision (lecture directe de
  l'image) éviterait les erreurs d'OCR, ici hors de notre contrôle.
- **Le prompt a été vérifié sur 5 reçus de dev seulement** (les règles, elles, ont été mises au point
  sur les 30 reçus de dev). Un prompt optimisé sur plus d'exemples ferait peut-être mieux.
- **Un seul jeu de données**, des reçus malaisiens en anglais et malais ; le français n'est pas testé.
- **Vérité terrain bruitée** (numéros d'immatriculation, quelques étiquettes fausses) : gardée telle
  quelle pour ne pas ajuster le test après coup, mais l'exactitude stricte sous-estime le LLM.
- **Pistes** : score de confiance par champ pour envoyer les cas douteux à un humain, extraction des
  lignes d'articles, comparaison avec un modèle de vision, mise en cache du prompt système pour
  réduire la latence.
