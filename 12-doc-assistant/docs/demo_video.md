# Script de la vidéo de démonstration (2 min 30)

Objectif : montrer en moins de 3 minutes un assistant **utile**, **vérifiable** et **prêt pour la
production**. Enregistrer l'écran en 1080p (OBS ou l'enregistreur du système), voix off en français.

| Temps | À l'écran | Voix off |
|---|---|---|
| 0:00 – 0:15 | Page d'accueil de l'assistant | « Les fiches du ministère du Travail répondent à presque toutes les questions des salariés, mais il y en a 260. Cet assistant y répond en citant ses sources, et il tourne entièrement en local, sans clé d'API. » |
| 0:15 – 0:45 | Clic sur l'exemple « Combien de jours de congé pour un mariage ? ». La réponse s'écrit en direct. | « La réponse arrive en streaming. Chaque affirmation porte un numéro de source. » |
| 0:45 – 1:05 | Clic sur la citation [1] : la carte de la source s'illumine, l'extrait se déplie, puis clic sur le titre qui ouvre la fiche officielle. | « Un clic sur la citation montre l'extrait utilisé, un autre ouvre la fiche officielle. On vérifie en deux secondes. » |
| 1:05 – 1:25 | Question hors sujet : « Quel est le taux de TVA dans la restauration ? » → refus. | « Hors de son périmètre, l'assistant refuse au lieu d'inventer. Sans ces garde-fous, le même modèle répondait faux à 10 questions sur 12. » |
| 1:25 – 1:50 | Terminal : `docker compose up` (accéléré), puis `curl localhost:8000/health` et `/api/usage`. | « En production : deux conteneurs, le modèle de langage et l'API. Santé, journal d'usage et métriques Prometheus sont exposés. » |
| 1:50 – 2:15 | Figure du benchmark du projet 08, puis `make regression` qui affiche « Tous les seuils sont respectés ». | « La récupération a été choisie par un benchmark de 13 configurations, et un test de non-régression de bout en bout bloque toute mise en production qui dégraderait la qualité. » |
| 2:15 – 2:30 | Retour à l'interface, lien vers le dépôt. | « Le code, les évaluations et les limites sont documentés dans le dépôt. » |

Conseils : préchauffer le modèle avant d'enregistrer (une première question hors caméra), masquer
les onglets et notifications, et couper les temps d'attente au montage plutôt que de les commenter.
