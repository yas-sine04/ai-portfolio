# 17 · Assistant de réunion : transcription, diarisation et compte rendu

> À partir d'un enregistrement, la chaîne produit une transcription attribuée à chaque locuteur et un
> compte rendu (résumé, décisions, actions, points ouverts). Tout tourne en local sur CPU, sans clé d'API :
> Whisper, un détecteur de parole, des empreintes vocales et un LLM de 4 milliards de paramètres. Chaque
> étape est évaluée séparément sur le corpus de réunions AMI, avec ses propres références : WER, DER,
> cpWER et ROUGE face aux résumés humains.

**Stack :** Python · faster-whisper (Whisper small, int8) · Silero VAD · WeSpeaker ResNet34 (ONNX Runtime) ·
scikit-learn · llama.cpp (Qwen3-4B-Instruct) · pyannote.metrics · jiwer · rouge-score · Gradio · pytest

## Résultats

**Données.** [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0) : réunions en anglais
de 4 personnes, enregistrées en salle et annotées à la main (mots horodatés, tours de parole, résumés).
J'utilise le mélange des micros-casques et le découpage officiel :

- **dev** : 18 réunions, qui servent à tous les réglages ;
- **test** : 16 réunions (9,1 h), lues une seule fois avec les réglages figés.

Les réunions ES, IS et TS sont des jeux de rôle (conception d'une télécommande). Les EN2002 sont des
réunions réelles, plus informelles et avec beaucoup de chevauchements.

### 1. Transcription (Whisper)

**Test** : les 16 réunions entières, modèle choisi sur le dev, normalisation anglaise de Whisper avant le
calcul du WER.

| Modèle | WER test [IC 95 %] | Substitutions | Suppressions | Insertions | Facteur temps réel (4 cœurs) |
|---|---|---|---|---|---|
| Whisper small (int8) | **27,3 %** [22,5 ; 31,6] | 4,8 % | 21,6 % | 0,9 % | 0,17 |

WER par série : 18,1 % (IS), 19,2 % (TS), 25,9 % (ES) et **37,0 % (EN2002)**.

![Choix du modèle Whisper](reports/figures/asr_modeles_dev.png)

- **Choix du modèle sur le dev.** La règle était fixée d'avance : WER minimal parmi les modèles qui
  tournent au moins deux fois plus vite que le temps réel (facteur ≤ 0,5). Elle a été appliquée à des
  extraits de 10 min de 6 réunions de dev.
  - small : 22,5 % ;
  - distil-small.en : 24,5 % ;
  - base : 24,7 % ;
  - tiny : 28,7 %.

  Les intervalles se recouvrent largement sur 1 h d'audio : l'écart entre small et base n'est pas établi.
  small reste à 0,16 de facteur temps réel.
- **Le test est plus difficile que le dev** (27,3 % contre 22,5 %). Ce n'est pas un surapprentissage, rien
  n'ayant été appris. L'écart vient surtout des réunions EN2002 (37 %), sans équivalent dans les extraits
  de dev.
- **Les erreurs sont surtout des mots omis** : 21,6 % de suppressions contre 4,8 % de substitutions
  (`scripts/analyse_suppressions.py`).
  - Whisper omet 63 % des « yeah » et 56 % des « okay ».
  - Ces acquiescements font 5,6 % des mots prononcés, mais 15,7 % des suppressions.
  - Le reste se répartit sur des mots courts (« it », « I », « is » : 25 à 28 % omis). C'est compatible
    avec deux comportements connus de Whisper : il nettoie les répétitions (« it's it's ») et ne
    transcrit qu'une voix quand deux personnes parlent en même temps. Je n'ai pas isolé ces deux causes.

  Pour un compte rendu, ces omissions coûtent peu. Pour une transcription verbatim, si.

### 2. Diarisation (qui parle quand)

La chaîne comporte quatre étapes, toutes réglées sur le dev :

1. détection de la parole (Silero VAD) ;
2. une empreinte vocale WeSpeaker toutes les 0,75 s, sur des fenêtres de 1,5 s ;
3. un regroupement agglomératif, avec un seuil de distance cosinus ;
4. le rattachement des groupes trop petits au groupe le plus proche.

**Test** : 16 réunions. DER avec la tolérance usuelle de 0,25 s autour de chaque changement de locuteur,
chevauchements compris.

| Méthode | DER [IC 95 %] | Parole manquée | Fausse alarme | Confusion | DER sans tolérance |
|---|---|---|---|---|---|
| Une seule personne (référence naïve) | 61,9 % [56,9 ; 65,3] | 12,8 % | 1,2 % | 47,9 % | 65,9 % |
| **Seuil réglé sur le dev** (nb de locuteurs estimé) | **15,9 %** [11,4 ; 20,5] | 12,8 % | 1,2 % | **2,0 %** | 25,1 % |
| Vrai nombre de locuteurs fourni (oracle) | 16,9 % [12,0 ; 21,9] | 12,8 % | 1,2 % | 2,9 % | 25,8 % |

![DER sur le test](reports/figures/der_test.png)

- **Les locuteurs sont rarement confondus** : 2,0 % du temps de parole. Le nombre de locuteurs est exact
  pour 11 réunions de test sur 16. Ailleurs, il est surestimé de 1 dans 4 cas et sous-estimé dans 1 cas.
- **L'essentiel de l'erreur est de la parole manquée (12,8 %), c'est-à-dire des chevauchements.**
  - La chaîne n'attribue qu'un locuteur à chaque instant.
  - Or 14,6 % du temps de parole du test (compté par locuteur) a lieu pendant qu'une autre personne parle.
  - Sans tolérance, ce plancher pèse lourd : 25,1 % de DER, dont au moins 14,6 points dus aux
    chevauchements.
- **Connaître le nombre de locuteurs n'aide pas ici** (16,9 % contre 15,9 %). Le cas TS3003a l'explique :
  - un participant y parle 83 % du temps, et deux autres moins de 4 % chacun ;
  - imposer 4 groupes découpe la voix dominante en morceaux (DER 51 %) ;
  - le seuil, lui, trouve 2 locuteurs (DER 16 %).
- **Les EN2002 sont les plus difficiles** : DER de 22 à 32 %, contre 4 à 16 % pour les jeux de rôle.

![Chronologie](reports/figures/chronologie_diarisation.png)

*IS1009a, 5 premières minutes. Les tours longs sont bien séparés. La personne D, qui intervient par
brèves répliques, est éclatée entre deux groupes (SPK_0 et SPK_3) : c'est le locuteur en trop de cette
réunion.*

### 3. Transcription attribuée (Whisper + diarisation) : cpWER

Le cpWER compare le texte de chaque locuteur au texte de référence du locuteur qui lui correspond le mieux.
Il compte à la fois les erreurs de transcription et les mots attribués à la mauvaise personne.

| Attribution des mots de Whisper | cpWER test [IC 95 %] |
|---|---|
| Tout à une seule personne | 110,8 % [103,5 ; 116,8] |
| **Diarisation automatique** | **30,6 %** [25,2 ; 35,5] |
| Tours de parole de la référence humaine | 32,7 % [26,6 ; 38,0] |

- **L'attribution coûte peu.** Le WER sans locuteurs est de 27,3 % ; le cpWER, de 30,6 %. Il ne monte
  donc que de 3,3 points quand on exige aussi le bon locuteur.
- **Résultat inattendu : la diarisation automatique fait mieux que la référence humaine**, de −1,4 point
  (IC [−2,3 ; −0,4], Wilcoxon apparié p = 0,004).
  - Mon hypothèse : les horodatages des mots de Whisper sont approximatifs aux changements de tour.
  - Avec la référence, dont les tours sont fins et se chevauchent, un mot mal placé de 0,3 s bascule chez
    le voisin.
  - Les segments automatiques, plus grossiers et sans chevauchement, absorbent ce décalage.
  - Je ne l'ai pas démontré : il faudrait des horodatages alignés de force.

### 4. Compte rendu (LLM local)

**Test** : les 12 réunions de test qui ont un résumé humain (ES2004, IS1009, TS3003). Le résumé est comparé
à la partie « abstract » du résumé humain d'AMI, en F1 ROUGE. Le LLM est Qwen3-4B-Instruct-2507, quantifié
en 4 bits et servi en local par llama.cpp. Il produit une sortie JSON contrainte : résumé, décisions, actions
et points ouverts.

| Système | ROUGE-1 [IC 95 %] | ROUGE-2 | ROUGE-L | Mots |
|---|---|---|---|---|
| Début de la réunion (lead, extractif) | 27,2 [24,0 ; 29,9] | 3,3 | 25,0 | 217 |
| TextRank (extractif) | 24,6 [22,4 ; 27,0] | 3,2 | 22,4 | 217 |
| LLM map-reduce, transcription manuelle | 36,4 [34,4 ; 38,1] | 6,3 | 32,9 | 217 |
| **LLM map-reduce, chaîne complète** (Whisper + diarisation) | **36,3** [34,3 ; 38,3] | 6,2 | 32,6 | 196 |
| LLM en un seul appel sur le début (troncature à 4 800 mots) | 40,0 [37,3 ; 42,6] | 8,1 | 35,9 | 240 |

Les deux références extractives sont coupées à la longueur du résumé « LLM map-reduce, transcription
manuelle ».

![ROUGE sur le test](reports/figures/rouge_test.png)

- **Le LLM dépasse nettement les extraits** : +9,2 points de ROUGE-1 sur « début de la réunion » et
  +11,8 sur TextRank. Il est meilleur sur les 12 réunions (Wilcoxon apparié p = 0,0005).
  - Un extrait recopie la conversation (« yeah, okay, so… »).
  - Un résumé humain la raconte (« The project manager presented… »).
- **Les erreurs de Whisper et de la diarisation ne dégradent pas le compte rendu.**
  - ROUGE-1 sur transcription manuelle moins ROUGE-1 sur chaîne complète : +0,1 point (IC [−1,6 ; +1,7], p = 0,73).
  - Chaque version gagne sur 6 réunions.
  - Le map-reduce travaille sur des notes qui résument déjà : les « yeah » omis et les mots mal transcrits
    pèsent peu.
- **Résultat inattendu : un seul appel sur le début de la transcription bat le map-reduce.**
  - L'écart est de +3,7 points de ROUGE-1 (IC [2,1 ; 5,3], p = 0,0015), sur 11 réunions sur 12.
  - Pourtant, cet appel n'a lu que 57 à 91 % des 9 réunions longues. Il a lu en entier les 3 réunions
    courtes, que le map-reduce découpait en 2 blocs.
  - La longueur n'explique pas l'écart : avec les deux résumés coupés à la même longueur, 39,9 contre 36,3,
    et la troncature gagne sur 10 réunions sur 12.
  - Le passage par des notes intermédiaires perd donc une partie de ce que retiennent les résumés humains.
    Une piste est le fil de la réunion : qui présente quoi, dans quel ordre.
  - Ce constat vient du test : il n'a servi à aucun réglage. Je l'ai vérifié ensuite sur les 15 réunions
    de dev : la troncature y fait 38,7 contre 36,6, soit +2,2 points (IC [−0,7 ; +5,0], p = 0,21, 8
    réunions gagnées sur 15). Le sens est le même, mais l'écart n'y est pas établi. Le système évalué
    reste donc le map-reduce, et la comparaison est une piste plutôt qu'un résultat.
- **Coût par réunion de test (map-reduce)** : 4,4 appels au LLM, 10 700 jetons lus et 9,8 min sur 4
  cœurs.
- **Lecture qualitative (Claude, assistant IA, sur TS3003a).** Le compte rendu fait sur la sortie de la
  chaîne est fidèle à la réunion, mais il omet les chiffres du budget (25 €, 12,50 €). Il dit aussi qu'une
  formation a été « programmée » alors qu'elle a eu lieu pendant la réunion.

### Temps de calcul (CPU 4 cœurs)

| Étape | Coût |
|---|---|
| Transcription (Whisper small int8) | 0,17 × la durée de l'audio |
| Diarisation (VAD + empreintes + regroupement) | 0,017 × la durée de l'audio |
| Compte rendu (Qwen3-4B Q4, llama.cpp) | 9,8 min par réunion de test (14 à 44 min d'audio), soit 4,4 appels |

## Démarche

1. **Évaluer chaque étape à part, avec sa propre référence.** Un seul score final ne dirait pas où
   la chaîne perd : WER pour la transcription, DER pour la diarisation, cpWER pour leur combinaison, ROUGE
   pour le compte rendu.
2. **Choisir le modèle Whisper sur le dev**, avec une règle écrite avant de mesurer (WER minimal sous une
   contrainte de vitesse). La vitesse a été mesurée avec le processeur libre.
3. **Régler la détection de parole sur le dev.**
   - Une grille de 3 paramètres est parcourue : seuil, silence minimal comblé, marge.
   - L'erreur de détection passe de 17,2 % (réglage initial) à 12,3 %.
   - Le réglage retenu manque moins de parole (10,3 % contre 16,5 %), contre un peu plus de fausses
     alarmes (2,0 % contre 0,6 %).
4. **Régler le regroupement des locuteurs sur le dev** (18 réunions, 39 combinaisons de paramètres).
   - Retenu : seuil de distance cosinus 0,7 et rattachement des groupes de moins de 2 % des fenêtres.
   - Sur le dev : DER 13,6 %, nombre de locuteurs exact pour 17 réunions sur 18.
5. **Corriger un défaut révélé par le mode « nombre de locuteurs connu ».**
   - Avec la liaison moyenne, quelques fenêtres bruitées formaient leurs propres groupes et de vrais
     locuteurs étaient fusionnés : DER de dev 28,7 %, pire que sans connaître le nombre.
   - Une ablation sur le dev (`scripts/ablation_oracle_k.py`) compare trois méthodes :
     - liaison moyenne : 28,7 % ;
     - Ward : 14,7 % ;
     - k-moyennes sur empreintes normalisées : 13,6 %.

     Les k-moyennes sont retenues.
6. **Résumer les longues réunions par map-reduce.**
   - La transcription est découpée en blocs de 2 500 mots, sans couper un tour de parole.
   - Le LLM prend des notes structurées sur chaque bloc.
   - Une dernière passe rédige le compte rendu à partir de ces notes.
   - Les sorties sont contraintes par un schéma JSON, appliqué par la grammaire de llama.cpp.
7. **Mettre au point la consigne finale sur le dev seulement.** En v1, 2 comptes rendus de dev sur 15
   étaient vides.
   - Cause : la liste des « problèmes » dépassait le budget de 900 jetons et le JSON coupé devenait
     illisible.
   - La v2 limite chaque liste à 6 éléments et porte le budget à 1 500 jetons. Une réponse encore coupée
     est relancée avec un budget plus grand, borné par la place restante dans le contexte.
   - Résultat sur le dev : plus aucun compte rendu vide, et ROUGE-1 inchangé sur les 13 réunions déjà
     correctes (0,368 contre 0,358). La v2 a été retenue avant de lancer le test.
8. **Comparer le compte rendu à des références simples.**
   - TextRank et « début de réunion » sont des extraits à longueur égale.
   - Une troncature, c'est-à-dire un seul appel sur ce qui tient dans le contexte, sert d'ablation du
     map-reduce.
   - Le résumé produit sur la sortie réelle de la chaîne (Whisper + diarisation) est comparé au résumé
     produit sur la transcription manuelle.

## À retenir

- **Une chaîne s'évalue étape par étape.** Le WER (27 %) semble mauvais, mais il est surtout fait
  d'acquiescements omis. Le cpWER n'ajoute que 3 points. Et le compte rendu est aussi bon sur la sortie
  automatique que sur la transcription manuelle. Sans ces mesures séparées, on aurait cherché à
  améliorer Whisper, alors que même une transcription parfaite ne donne pas un meilleur compte rendu.
- **Une référence naïve, et une référence « trop forte », sont toutes deux instructives.** Fournir le
  vrai nombre de locuteurs n'aide pas, et la référence humaine fait moins bien que la diarisation
  automatique au cpWER. Chaque fois, l'explication tient à une hypothèse cachée : des groupes de taille
  comparable dans le premier cas, des horodatages exacts dans le second.
- **Lire les sorties ratées avant de régler.** Les comptes rendus vides de la v1 ne venaient pas du modèle
  mais d'un budget de jetons trop court : le JSON était coupé. La correction tient en deux lignes de
  consigne et une relance, et elle a été validée sur le dev.
- **Un résultat inattendu sur le test ne justifie pas de changer le système.** La troncature bat le
  map-reduce sur le test, mais pas de façon établie sur le dev. Je le rapporte comme une piste.

## Lancer le projet

```bash
make install                 # paquet + Gradio + pytest
make models                  # WeSpeaker (ONNX) + Whisper small
bash ../scripts/start_llm.sh # serveur LLM local (llama.cpp, Qwen3-4B Q4) sur le port 8080
```

Un enregistrement quelconque (wav, mp3, m4a…), en ligne de commande ou dans l'application web :

```bash
meeting-notes reunion.m4a -o compte_rendu.md --langue-cr fr    # --locuteurs 4 si le nombre est connu
meeting-app                                                     # http://127.0.0.1:7860
```

Exemple de sortie, non retouchée : [`examples/compte_rendu_IS1009a_extrait.md`](examples/compte_rendu_IS1009a_extrait.md).

Reproduire l'évaluation : environ 1,5 h de transcription et 4 à 5 h de comptes rendus sur 4 cœurs.

```bash
make data                    # audio AMI (Hugging Face) + annotations officielles
make asr-select asr-test     # choix de Whisper sur le dev, WER sur le test
make vad diar-dev diar-test  # réglages sur le dev, DER et cpWER sur le test
make summary-dev summary-test figures
make test                    # 35 tests
```

## Structure

```
src/meeting/
  asr.py            Whisper (faster-whisper) : mots horodatés, facteur temps réel
  diarization.py    VAD Silero, fenêtres, empreintes WeSpeaker, regroupement, segments
  transcript.py     fusion mots + locuteurs, tours de parole, rendu
  summarize.py      map-reduce avec le LLM local, sortie JSON contrainte, relance si réponse coupée
  baselines.py      TextRank et « début de réunion »
  pipeline.py       chaîne complète pour un fichier audio
  cli.py, app.py    ligne de commande et application Gradio
  ami.py, prepare.py  lecture du corpus AMI et de ses annotations
  metrics.py        WER, cpWER, DER (pyannote.metrics), ROUGE, IC bootstrap, tests appariés
  eval_asr.py, eval_diar.py, eval_summary.py, figures.py
examples/           sortie brute de meeting-notes sur 3 min d'une réunion de test
scripts/            téléchargements, ablation du regroupement, analyse des suppressions
reports/            résultats JSON (dev et test) et figures
tests/              35 tests (métriques, fusion, regroupement, map-reduce avec un faux LLM, chaîne)
```

## Limites et pistes

- **Anglais uniquement, et un seul type de réunion.** AMI est enregistré en salle, avec des micros-casques
  mélangés : c'est plus propre qu'un appel visio ou un micro de table. Les réunions EN2002, plus proches
  d'une vraie réunion, sont déjà nettement plus difficiles (WER 37 %, DER 22 à 32 %).
- **Whisper invente parfois du texte.** Sur l'extrait de démonstration (IS1009a, 3 min passées en m4a dans
  `meeting-notes`), la transcription finit par « I don't know » répété quatre fois, absent de la
  référence. C'est une hallucination connue de Whisper sur la fin d'un segment. Le compte rendu du même
  extrait traduit aussi « television remote control » par « téléviseur à distance ». (Lecture de Claude,
  assistant IA.)
- **Le nombre de locuteurs est moins fiable sur un extrait court.** Le seuil a été réglé sur des réunions
  entières. Sur la première minute du même extrait, passée dans l'application, la chaîne trouve 5
  locuteurs pour 4. `--locuteurs` permet d'imposer le nombre, mais sur les réunions entières du test cela n'aidait pas en moyenne (16,9 % de DER contre 15,9 %).
- **Les chevauchements sont ignorés.** La diarisation attribue un seul locuteur à chaque instant, ce qui
  fixe un plancher de 14,6 points de DER sans tolérance. Un modèle de segmentation qui détecte les
  chevauchements (de type pyannote) lèverait ce plancher, mais coûterait sans doute bien plus cher sur CPU (non mesuré).
- **ROUGE mesure le recouvrement de mots, pas la fidélité.** Un compte rendu peut inventer une décision et
  garder un bon ROUGE. La seule lecture qualitative est la mienne (Claude, assistant IA), sur une réunion :
  elle a trouvé deux erreurs. Il faudrait une évaluation humaine des décisions et des actions, réunion par
  réunion, ou une vérification automatique des faits contre la transcription.
- **12 réunions de test seulement pour le compte rendu**, venant de 3 séries. Les intervalles sont larges,
  et seuls les écarts importants (LLM contre extraits) sont nets.
- **Le compte rendu est lent** : environ 10 min par réunion sur 4 cœurs, soit le poste le plus coûteux de la
  chaîne. Un GPU ou un modèle plus petit pour la prise de notes réduirait ce temps.
- **Pistes.**
  - Un seul appel quand la transcription tient dans le contexte, et le map-reduce au-delà. Ce choix
    serait à valider sur le dev, avec plus de réunions.
  - Un contexte plus long pour le LLM, afin de ne plus tronquer.
  - Des noms de locuteurs à la place de SPK_0, par exemple en les reconnaissant quand ils se présentent.
