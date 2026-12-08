# Vérification visuelle des annotations (personnes sans casque annoté)

Ces jugements sont ceux de **Claude (assistant IA)**, pas d'un annotateur humain.

**Question posée.** Une personne annotée qui n'a ni casque (`helmet`) ni tête nue (`no-helmet`) annotés dans la zone de sa tête porte-t-elle réellement un casque ?

**Combien de personnes sont concernées.** Calculé par `python -m ppe.audit` (zones de `compliance.head_region` et `torso_region`).

| découpage | personnes annotées | sans casque ni tête nue annotés | sans gilet ni « sans gilet » annotés |
|---|---|---|---|
| train | 2 362 | 296 (12,5 %) | 703 (29,8 %) |
| valid | 241 | 14 (5,8 %) | 55 (22,8 %) |
| test | 214 | 19 (8,9 %) | 66 (30,8 %) |

**Échantillon.** 12 cas tirés au hasard dans le train (graine 3), visibles dans [`figures/lacunes_annotation.jpg`](figures/lacunes_annotation.jpg). La personne est encadrée en magenta, la zone de tête en blanc.

| verdict | cas |
|---|---|
| casque visible mais non annoté | 10 / 12 |
| douteux (couvre-chef bleu, casque ou bonnet ?) | 1 / 12 |
| tête nue non annotée en `no-helmet` | 1 / 12 |

**Conséquences.** Elles portent sur l'apprentissage et sur la mesure.

- **Apprentissage.** La plupart des lacunes sont des casques non annotés : le modèle apprend que certains casques sont du « fond ». Le rappel de la classe casque baisse, et la méthode par règle (« personne sans casque détecté = infraction ») signale alors des infractions qui n'existent pas.
- **Mesure.** La vérité terrain « image en infraction casque » repose uniquement sur les boîtes `no-helmet`. Une vraie tête nue non annotée (1 cas sur 12 ici) compte comme faux positif si une méthode la signale. La précision mesurée est donc légèrement pessimiste.
- **Gilets.** Les annotations de gilets sont encore plus lacunaires (≈ 30 % des personnes).

## Images de test contenant une tête nue annotée

Il y en a 11 sur 90 ; toutes ont été regardées, avec le même avertissement (jugement de Claude, assistant IA).

- **9 images** montrent un chantier, un atelier ou un entrepôt.
- **2 images** sont des salles de classe : enfants et enseignante, avec des têtes annotées `no-helmet`.

Le jeu considère donc toute tête nue comme une « infraction », même hors chantier. Le détecteur apprend à repérer une tête sans casque, pas à juger si le casque est obligatoire dans la scène.
