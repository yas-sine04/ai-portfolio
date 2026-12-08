"""Questions du benchmark et de la mise au point, avec la façon d'obtenir la vérité terrain.

- calcul : expression Python exacte (gold = sa valeur) ;
- sql : requête de référence exécutée sur la base (gold = sa valeur) ;
- wikipedia : réponse et phrase-preuve relevées dans l'article ; build_benchmark vérifie que la
  phrase-preuve figure bien dans la révision lue, et enregistre le numéro de révision ;
- multi : combinaison (requêtes SQL et/ou faits Wikipédia, puis calcul).

Tolérance numérique : `tol` absolue (par défaut 0,01, soit le centime). Les réponses textuelles sont
acceptées si elles contiennent l'un des alias (sans accents ni majuscules).

Les questions de mise au point (DEV) servent à régler le prompt et les outils ; celles du benchmark
(TEST) ne sont exécutées qu'une fois, pour le rapport.
"""

CHURN_RATE = ("SELECT 100.0 * avg(CASE WHEN Churn THEN 1 ELSE 0 END) FROM clients WHERE Contract = '{}'")

TEST = [
    # ---------------------------------------------------------------- calcul
    {"id": "c01", "category": "calcul", "question": "Combien font 48 793 × 7 219 ?", "expr": "48793 * 7219", "tol": 0},
    {"id": "c02", "category": "calcul", "question": "Quelle est la racine carrée de 7 529 536 ?", "expr": "7529536 ** 0.5"},
    {"id": "c03", "category": "calcul", "question": "Un capital de 15 000 € est placé à 3,2 % par an avec intérêts "
     "composés annuellement. Que vaut-il après 17 ans, au centime près ?", "expr": "15000 * 1.032 ** 17"},
    {"id": "c04", "category": "calcul", "question": "Un article coûte 249,90 € TTC avec une TVA de 20 %. Quel est son "
     "prix hors taxes, au centime près ?", "expr": "249.90 / 1.2"},
    {"id": "c05", "category": "calcul", "question": "Combien font 17,5 % de 8 432 ?", "expr": "0.175 * 8432"},
    {"id": "c06", "category": "calcul", "question": "Combien de secondes y a-t-il dans 3 semaines, 4 jours et 7 heures ?",
     "expr": "(3 * 7 + 4) * 86400 + 7 * 3600", "tol": 0},
    {"id": "c07", "category": "calcul", "question": "Un salaire passe de 2 340 € à 2 527,20 €. Quelle est la hausse, "
     "en pourcentage ?", "expr": "(2527.20 / 2340 - 1) * 100"},
    {"id": "c08", "category": "calcul", "question": "Quelle est la mensualité d'un prêt de 200 000 € sur 20 ans au taux "
     "annuel de 3,6 % (taux mensuel = taux annuel / 12), au centime près ?",
     "expr": "200000 * (0.036 / 12) / (1 - (1 + 0.036 / 12) ** -240)"},
    {"id": "c09", "category": "calcul", "question": "Quel est le reste de la division euclidienne de 123 456 789 par 97 ?",
     "expr": "123456789 % 97", "tol": 0},
    {"id": "c10", "category": "calcul", "question": "Quelle est la moyenne de 12,5 ; 17,25 ; 9,75 ; 14 et 11,5 ?",
     "expr": "(12.5 + 17.25 + 9.75 + 14 + 11.5) / 5"},
    {"id": "c11", "category": "calcul", "question": "Combien vaut 2 puissance 40 ?", "expr": "2 ** 40", "tol": 0},
    {"id": "c12", "category": "calcul", "question": "Une voiture parcourt 387 km en 4 h 18 min. Quelle est sa vitesse "
     "moyenne en km/h, à 0,1 près ?", "expr": "387 / (4 + 18 / 60)", "tol": 0.05},
    # ---------------------------------------------------------------- sql (base des clients Telco)
    {"id": "s01", "category": "sql", "question": "Combien de clients compte la base de l'opérateur télécom ?",
     "sql": "SELECT count(*) FROM clients", "tol": 0},
    {"id": "s02", "category": "sql", "question": "Combien de clients de l'opérateur ont résilié leur abonnement ?",
     "sql": "SELECT count(*) FROM clients WHERE Churn", "tol": 0},
    {"id": "s03", "category": "sql", "question": "Quel est le taux de résiliation, en pourcentage, des clients ayant un "
     "contrat mensuel (sans engagement) ?", "sql": CHURN_RATE.format("Month-to-month"), "tol": 0.1},
    {"id": "s04", "category": "sql", "question": "Quel est le taux de résiliation, en pourcentage, des clients abonnés "
     "à la fibre optique ?", "sql": "SELECT 100.0 * avg(CASE WHEN Churn THEN 1 ELSE 0 END) FROM clients "
     "WHERE InternetService = 'Fiber optic'", "tol": 0.1},
    {"id": "s05", "category": "sql", "question": "Quel est le montant mensuel moyen facturé aux clients seniors (65 ans "
     "et plus), au centime près ?", "sql": "SELECT avg(MonthlyCharges) FROM clients WHERE SeniorCitizen = 1"},
    {"id": "s06", "category": "sql", "question": "Quelle est l'ancienneté moyenne, en mois, des clients qui ont résilié "
     "(à 0,1 près) ?", "sql": "SELECT avg(tenure) FROM clients WHERE Churn", "tol": 0.05},
    {"id": "s07", "category": "sql", "question": "Quel moyen de paiement a le taux de résiliation le plus élevé parmi les "
     "clients de l'opérateur ?", "sql": "SELECT PaymentMethod FROM clients GROUP BY 1 "
     "ORDER BY avg(CASE WHEN Churn THEN 1 ELSE 0 END) DESC LIMIT 1", "aliases": ["electronic check", "cheque electronique"]},
    {"id": "s08", "category": "sql", "question": "Combien de clients de l'opérateur n'ont pas d'accès internet ?",
     "sql": "SELECT count(*) FROM clients WHERE InternetService = 'No'", "tol": 0},
    {"id": "s09", "category": "sql", "question": "Quel est le total des montants mensuels facturés aux clients qui n'ont "
     "pas résilié, au centime près ?", "sql": "SELECT sum(MonthlyCharges) FROM clients WHERE NOT Churn", "tol": 0.01},
    {"id": "s10", "category": "sql", "question": "Parmi les clients en contrat de deux ans, quelle part (en %) paie par "
     "virement bancaire automatique ?", "sql": "SELECT 100.0 * avg(CASE WHEN PaymentMethod = 'Bank transfer (automatic)' "
     "THEN 1 ELSE 0 END) FROM clients WHERE Contract = 'Two year'", "tol": 0.1},
    {"id": "s11", "category": "sql", "question": "Combien de clients ont à la fois l'option de streaming TV et l'option "
     "de streaming de films ?", "sql": "SELECT count(*) FROM clients WHERE StreamingTV = 'Yes' AND StreamingMovies = 'Yes'",
     "tol": 0},
    {"id": "s12", "category": "sql", "question": "Quel est le montant total facturé le plus élevé pour un client "
     "(TotalCharges), au centime près ?", "sql": "SELECT max(TotalCharges) FROM clients"},
    # ---------------------------------------------------------------- wikipedia (faits vérifiés dans l'article)
    {"id": "w01", "category": "wikipedia", "question": "En quelle année l'entreprise Michelin a-t-elle été créée ?",
     "gold": 1889, "tol": 0, "page": "Michelin", "evidence": "créé en 1889"},
    {"id": "w02", "category": "wikipedia", "question": "Qui a fondé le Festival d'Avignon ?", "aliases": ["jean vilar"],
     "page": "Festival d'Avignon", "evidence": "Fondé en septembre 1947 par Jean Vilar"},
    {"id": "w03", "category": "wikipedia", "question": "Qui a créé l'entreprise Decathlon ?", "aliases": ["michel leclercq"],
     "page": "Decathlon (entreprise)", "evidence": "créée en 1976 par Michel Leclercq"},
    {"id": "w04", "category": "wikipedia", "question": "À quelle date exacte la ligne 14 du métro de Paris a-t-elle été "
     "inaugurée ?", "aliases": ["15 octobre 1998"], "page": "Ligne 14 du métro de Paris",
     "evidence": "Inaugurée le 15 octobre 1998"},
    {"id": "w05", "category": "wikipedia", "question": "En quelle année est née la mathématicienne Sophie Germain ?",
     "gold": 1776, "tol": 0, "page": "Sophie Germain", "evidence": "née le 1er avril 1776"},
    {"id": "w06", "category": "wikipedia", "question": "En quelle année l'école de médecine de Montpellier a-t-elle reçu "
     "une reconnaissance pontificale ?", "gold": 1220, "tol": 0, "page": "Université de Montpellier",
     "evidence": "En 1220, le cardinal Conrad"},
    {"id": "w07", "category": "wikipedia", "question": "Combien d'habitants comptait la ville de Mende au recensement de "
     "2023 ?", "gold": 12464, "tol": 0, "page": "Mende", "evidence": "12 464 habitants au recensement de 2023"},
    {"id": "w08", "category": "wikipedia", "question": "Qui est le concepteur du canal du Midi ?",
     "aliases": ["pierre-paul riquet", "pierre paul riquet"], "page": "Canal du Midi", "evidence": "Pierre-Paul Riquet, son concepteur"},
    {"id": "w09", "category": "wikipedia", "question": "En quelle année a commencé la construction du château de Chambord ?",
     "gold": 1519, "tol": 0, "page": "Château de Chambord", "evidence": "28 années de sa construction (1519-1547)"},
    {"id": "w10", "category": "wikipedia", "question": "Qui pilotait l'Airbus A380 lors de son premier vol ?",
     "aliases": ["jacques rosay"], "page": "Airbus A380", "evidence": "piloté par Jacques Rosay"},
    {"id": "w11", "category": "wikipedia", "question": "À quelle date la gare de Lyon-Part-Dieu a-t-elle été mise en "
     "service ?", "aliases": ["13 juin 1983"], "page": "Gare de Lyon-Part-Dieu", "evidence": "mise en service le 13 juin 1983"},
    {"id": "w12", "category": "wikipedia", "question": "En quel mois et quelle année le musée du Louvre a-t-il été inauguré ?",
     "aliases": ["aout 1793"], "page": "Musée du Louvre", "evidence": "inaugurant le musée en août 1793"},
    # ---------------------------------------------------------------- multi-outils
    {"id": "m01", "category": "multi", "question": "Le taux de résiliation des clients en contrat mensuel est combien de "
     "fois plus élevé que celui des clients en contrat de deux ans ? Arrondis à 0,1.",
     "sql_expr": [CHURN_RATE.format("Month-to-month"), CHURN_RATE.format("Two year")], "expr": "{0} / {1}", "tol": 0.05},
    {"id": "m02", "category": "multi", "question": "Quelle est la différence entre le montant mensuel moyen des clients "
     "fibre optique et celui des clients DSL, en dollars, au centime près ?",
     "sql_expr": ["SELECT avg(MonthlyCharges) FROM clients WHERE InternetService = 'Fiber optic'",
                  "SELECT avg(MonthlyCharges) FROM clients WHERE InternetService = 'DSL'"], "expr": "{0} - {1}"},
    {"id": "m03", "category": "multi", "question": "Si les clients qui ont résilié étaient restés 12 mois de plus en payant "
     "leur montant mensuel actuel, combien de dollars l'opérateur aurait-il encaissés en plus ?",
     "sql_expr": ["SELECT sum(MonthlyCharges) FROM clients WHERE Churn"], "expr": "12 * {0}", "tol": 0.01},
    {"id": "m04", "category": "multi", "question": "Quelle part, en pourcentage, du total des montants mensuels facturés "
     "provient des clients en contrat mensuel ?",
     "sql_expr": ["SELECT sum(MonthlyCharges) FROM clients WHERE Contract = 'Month-to-month'",
                  "SELECT sum(MonthlyCharges) FROM clients"], "expr": "100 * {0} / {1}", "tol": 0.1},
    {"id": "m05", "category": "multi", "question": "Combien d'années séparent la création de Michelin de celle de Decathlon ?",
     "gold": 1976 - 1889, "tol": 0, "pages": ["Michelin", "Decathlon (entreprise)"]},
    {"id": "m06", "category": "multi", "question": "Quel âge aurait la mathématicienne Sophie Germain le 1er avril 2026 ?",
     "gold": 2026 - 1776, "tol": 0, "pages": ["Sophie Germain"]},
    {"id": "m07", "category": "multi", "question": "Combien d'années se sont écoulées entre le premier vol du Concorde et "
     "celui de l'Airbus A380 ?", "gold": 2005 - 1969, "tol": 0, "pages": ["Concorde (avion)", "Airbus A380"],
     "evidence_pages": {"Concorde (avion)": "Son premier vol a eu lieu en 1969", "Airbus A380": "Le premier vol de l'A380 a lieu le 27 avril 2005"}},
    {"id": "m08", "category": "multi", "question": "Combien d'années séparent l'inauguration du musée du Louvre de la mise "
     "en service de la gare de Lyon-Part-Dieu ?", "gold": 1983 - 1793, "tol": 0,
     "pages": ["Musée du Louvre", "Gare de Lyon-Part-Dieu"]},
]

DEV = [
    {"id": "d01", "category": "calcul", "question": "Combien font 7 891 × 3 457 ?", "expr": "7891 * 3457", "tol": 0},
    {"id": "d02", "category": "calcul", "question": "Quel est le prix TTC d'un article à 84,50 € HT avec une TVA de 5,5 %, "
     "au centime près ?", "expr": "84.50 * 1.055"},
    {"id": "d03", "category": "sql", "question": "Combien de clients de l'opérateur ont souscrit l'option de sécurité en "
     "ligne ?", "sql": "SELECT count(*) FROM clients WHERE OnlineSecurity = 'Yes'", "tol": 0},
    {"id": "d04", "category": "sql", "question": "Quelle est l'ancienneté moyenne, en mois, des clients en contrat d'un an "
     "(à 0,1 près) ?", "sql": "SELECT avg(tenure) FROM clients WHERE Contract = 'One year'", "tol": 0.05},
    {"id": "d05", "category": "wikipedia", "question": "Quelle est la hauteur de la tour Eiffel avec ses antennes, en "
     "mètres ?", "gold": 330, "tol": 0, "page": "Tour Eiffel", "evidence": "330 m de hauteur (avec antennes)"},
    {"id": "d06", "category": "wikipedia", "question": "Quel architecte a conçu le viaduc de Millau ?",
     "aliases": ["norman foster"], "page": "Viaduc de Millau", "evidence": "solution de Norman Foster"},
    {"id": "d07", "category": "multi", "question": "Combien de pieds mesure la tour Eiffel avec ses antennes (1 pied = "
     "0,3048 m) ? Arrondis à l'unité.", "gold": 330 / 0.3048, "tol": 0.6, "pages": ["Tour Eiffel"]},
]
