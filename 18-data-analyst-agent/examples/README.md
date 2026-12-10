# Exemples de réponses de l'API

Réponses brutes de `POST /api/ask` (image Docker du projet, LLM local Qwen3-4B-Instruct), enregistrées telles
quelles. Seul le champ `chart_png` (graphique en base64) a été retiré.

- `telco_taux_churn_par_contrat.json` : CSV Telco Customer Churn (IBM, 7 043 clients) importé par
  `/api/upload`, question posée en français. Les trois taux ont été recalculés avec pandas : identiques
  (42,71 %, 11,27 %, 2,83 %).
- `bird_financial_q197.json` : question 197 de BIRD Mini-Dev (base `financial`, partie dev). Résultat
  identique à celui de la requête de référence (430,45 %).

Ce sont deux réussites choisies pour illustrer le format de réponse, pas un échantillon représentatif :
la précision mesurée sur le test est de 11 % (voir le README du projet).
