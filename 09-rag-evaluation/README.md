# 09 · Évaluer un RAG : LLM juge validé, métriques de contexte

> Mesurer la qualité d'un assistant RAG au-delà de « ça a l'air bien » : **exactitude**,
> **fidélité** aux sources, **pertinence**, **précision et rappel du contexte**. Le LLM juge est
> lui-même **validé contre des annotations** avant qu'on se fie à ses verdicts. Application :
> la configuration du projet 07 est-elle vraiment battue par celle optimisée au projet 08 ?

**Stack :** Python · llama.cpp (Qwen3-4B en juge et en générateur) · pandas · bootstrap apparié · pytest

## Résultats

Deux systèmes, même LLM (Qwen3-4B), même prompt, 4 extraits chacun, sur les **55 questions test**
du projet 08 (jamais utilisées pour un choix). IC 95 % bootstrap entre crochets.

| Métrique | J07 : récursif + dense | J08 : taille fixe + hybride + BGE-M3 | Différence appariée (J08 − J07) |
|---|---|---|---|
| Précision du contexte (sans LLM) | 0,470 [0,364 ; 0,585] | **0,665** [0,562 ; 0,762] | **+0,196** [+0,076 ; +0,311], p = 0,003 |
| Rappel du contexte (sans LLM) | 0,665 [0,549 ; 0,782] | **0,820** [0,733 ; 0,902] | **+0,155** [+0,041 ; +0,272], p = 0,01 |
| Réponses correctes (LLM juge) | 58,2 % [45,5 ; 71,0] | 69,1 % [56,4 ; 80,0] | +10,9 pts [−3,6 ; +25,5], p = 0,16 |
| Verdicts correct / partiel / incorrect / refus | 32 / 12 / 6 / 5 | 38 / 12 / 2 / 3 | |
| Fidélité : part d'affirmations soutenues | 0,878 [0,819 ; 0,930] | 0,885 [0,839 ; 0,925] | +0,010 [−0,059 ; +0,082], p = 0,83 |
| Taux de refus | 9,1 % | 5,5 % | −3,6 pts [−10,9 ; +3,6], p = 0,45 |
| Latence médiane (CPU) | 25,8 s | 38,2 s | +12,4 s |

![Qualité des deux systèmes et validation du juge](reports/figures/evaluation.png)

**Validation du LLM juge** sur 40 réponses annotées avant de lancer le juge (20 par système) :

| | Accord brut | Kappa de Cohen | Lecture |
|---|---|---|---|
| Exactitude (correct / partiel / incorrect) | 77,5 % | **0,26** | accord faible une fois le hasard retiré |
| Exactitude (correct ou non) | 85,0 % | 0,48 | accord modéré |
| Fidélité (toutes les affirmations soutenues ?) | 77,5 % | 0,51 | accord modéré |

- **Le juge est indulgent sur l'exactitude.** Sur les 8 réponses annotées « partiel » ou « incorrect »,
  il en déclare 4 correctes. Exemple : une réponse qui commence par « Non, on ne peut pas choisir
  n'importe quelle forme juridique » alors que la référence dit l'inverse (q010, système J07).
  Il ne retrouve aucune des 3 réponses annotées « incorrect ».
- **Il est plus sévère sur la fidélité** : 60 % des réponses entièrement fidèles selon lui, contre
  72,5 % selon les annotations. Il se trompe dans les deux sens. Il rejette « 65 000 postes ont été
  créés grâce au FDI » alors que l'extrait le dit mot pour mot (q107). À l'inverse, il valide un
  « notamment pour les heures supplémentaires » absent de l'extrait (q102).
- **La « pertinence » n'apporte rien** : sur les 102 réponses jugées, le juge l'a calquée 102 fois
  sur le verdict d'exactitude (correct → oui, partiel → partiellement, incorrect → non). Elle est
  retirée de la figure.
- **Les annotations confirment la direction** : sur l'échantillon annoté, 14 réponses correctes sur
  20 pour J07 et 18 sur 20 pour J08 (le juge : 15 et 19).

## Démarche

1. **Questions de test jamais utilisées pour un choix.** Les questions sont celles du projet 08,
   relues, et seulement leur **moitié test** : la meilleure configuration du projet 08 a été choisie
   sur l'autre moitié. Chaque question a un passage de référence (positions exactes dans la fiche)
   et une réponse de référence.
2. **Deux systèmes complets**, même LLM, même prompt, 4 extraits chacun :
   la configuration du projet 07 (découpage récursif, recherche dense) et la meilleure du projet 08,
   choisie sur la moitié dev (découpage à taille fixe, hybride BM25 + E5, reranker BGE-M3).
3. **Métriques de contexte, sans LLM** (`metrics.py`), calculées à partir des positions :
   - *précision du contexte* : précision moyenne (AP) des extraits classés, qui récompense un extrait
     pertinent placé en tête ;
   - *rappel du contexte* : part du passage de référence présente dans l'union des extraits.
4. **LLM juge** (`judge.py`), deux appels à température 0 et en JSON par réponse :
   - *fidélité* : la réponse est découpée en affirmations ; le juge dit pour chacune si les extraits
     la soutiennent. Score = part d'affirmations soutenues ;
   - *exactitude* (correct / partiel / incorrect) par rapport à la réponse de référence, et
     *pertinence* (la réponse traite-t-elle la question ?).
   Un refus n'est pas jugé : il est compté à part. Un JSON invalide déclenche une nouvelle tentative.
   Le découpage ne coupe pas après une initiale d'article de code (« L. 1234-5 ») ni une abréviation.
5. **Validation du juge.** Un échantillon de 40 réponses (moitié par système, ordre mélangé) est
   annoté **avant** de lancer le juge, sans voir ses verdicts. L'accord est mesuré par le kappa de
   Cohen, qui corrige l'accord dû au hasard.
6. **Comparaison appariée** : les deux systèmes répondent aux mêmes questions. On calcule
   l'intervalle de confiance bootstrap de la différence question par question, plus sensible que de
   comparer deux moyennes indépendantes.

## À retenir

- **Mieux récupérer se mesure nettement sur le contexte** (+20 points de précision, +15 points de
  rappel, tous deux significatifs), **mais l'effet sur les réponses reste incertain** : +11 points de
  réponses correctes, avec un intervalle qui inclut zéro. Avec 55 questions, l'erreur type de la
  différence est d'environ 7 points ; pour qu'un écart de 11 points soit significatif, il faudrait à
  peu près deux fois plus de questions.
- **La fidélité ne dépend pas de la récupération** : environ 88 % des affirmations sont soutenues dans
  les deux systèmes. Elle dépend du générateur et du prompt, pas des extraits fournis.
- **Un juge non validé peut induire en erreur.** 77,5 % d'accord brut semble rassurant, mais la
  plupart des réponses sont correctes : en retirant l'accord dû au hasard, le kappa tombe à 0,26. Ses
  chiffres absolus sont biaisés (trop indulgent sur l'exactitude, trop sévère sur la fidélité). Il
  reste utilisable pour **comparer** deux systèmes, puisque ses biais touchent les deux de la même
  façon et que sa conclusion va dans le même sens que les annotations.
- **Relire les sorties intermédiaires du juge** a révélé deux défauts invisibles dans les moyennes :
  le découpage en affirmations coupait « articles L. 3341-7 » après « L. », ce qui faussait 13
  réponses (2 en erreur JSON) ; et la pertinence n'était qu'une copie du verdict. Le découpage est
  corrigé et testé, et les 13 réponses ont été rejugées (`--recheck-claims`).
- **Le gain a un coût** : 12 s de plus par réponse (médianes) : 7,7 s de récupération, surtout le
  reranker BGE-M3, et 4,5 s de génération en plus, car les extraits à taille fixe sont plus longs
  (1 316 tokens de prompt contre 1 051). C'est pourquoi l'assistant du projet 12 utilise le reranker MiniLM, à peine moins bon (projet 08).

## Lancer le projet

```bash
make install
make -C ../07-rag-chatbot llm         # serveur LLM local
make -C ../08-advanced-rag benchmark  # (si pas déjà fait) choisit la meilleure configuration
make generate                         # réponses des deux systèmes
make annotate ANNOTATOR="Prénom Nom"  # annotation de référence, sans voir le juge
make judge                            # LLM juge
make report                           # métriques, validation du juge, figure
make test                             # 9 tests, sans LLM
```

## Structure

```
09-rag-evaluation/
├── src/rageval/
│   ├── systems.py    # systèmes évalués (récupération du projet 08 + génération du projet 07)
│   ├── generate.py   # réponses des deux systèmes (cache reprenable)
│   ├── metrics.py    # précision / rappel du contexte, kappa de Cohen
│   ├── judge.py      # LLM juge : fidélité (par affirmation), exactitude, pertinence
│   ├── annotate.py   # annotation de référence interactive
│   └── report.py     # agrégation, IC bootstrap, comparaison appariée, validation du juge
├── data/             # réponses, verdicts, annotations
└── reports/          # métriques et figure
```

## Limites et pistes

- **Les annotations de référence ont été faites par Claude (assistant IA)**, pas par un juriste. Elles
  ont été faites avant le juge et sans voir ses verdicts, mais **en sachant quel système avait
  produit chaque réponse**, ce qui peut biaiser. `make annotate ANNOTATOR="Prénom Nom"` permet à un
  humain de les refaire (ordre mélangé) ; le rapport compare alors le juge à ses annotations.
- **Le juge est le même modèle que le générateur** (Qwen3-4B) : il peut favoriser ses propres
  formulations. Un juge plus grand et d'une autre famille, validé de la même façon, serait préférable.
- **Petit échantillon** : 55 questions par système et 40 réponses annotées, d'où des intervalles
  larges. Les questions ont été écrites par le LLM local à partir d'un passage, puis relues (projet 08).
- **Une seule réponse de référence par question** : une réponse juste mais différente est pénalisée.
  Par exemple, q009 attend l'Agefiph alors que les fiches citent aussi Cap emploi et les MDPH.
- **Pistes** : doubler le nombre de questions, faire annoter par deux humains (accord inter-annotateurs
  comme plafond du juge), juger plusieurs fois pour mesurer la stabilité, suivre ces métriques en
  continu sur des questions réelles anonymisées.
