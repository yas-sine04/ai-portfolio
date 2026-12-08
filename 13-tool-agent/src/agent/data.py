"""Base DuckDB des clients Telco (données réelles du projet 01) interrogée par l'outil SQL.

Les types sont détectés par DuckDB : les colonnes Yes/No deviennent des booléens (Churn, Partner…),
TotalCharges un nombre (NULL pour les 11 clients arrivés ce mois-ci, vides dans le CSV). Les noms de
colonnes d'origine sont gardés.
"""
from __future__ import annotations

import duckdb

from .config import TELCO_CSV, TELCO_DB

DESCRIPTIONS = {
    "clients.customerID": "identifiant du client",
    "clients.SeniorCitizen": "1 si le client a 65 ans ou plus, sinon 0",
    "clients.tenure": "ancienneté en mois",
    "clients.MonthlyCharges": "montant facturé chaque mois (dollars)",
    "clients.TotalCharges": "montant total facturé depuis l'arrivée (dollars ; NULL pour 11 nouveaux clients)",
    "clients.Churn": "true si le client a résilié son abonnement (churn)",
    "clients.Contract": "type de contrat",
    "clients.InternetService": "type d'accès internet",
    "clients.PaymentMethod": "moyen de paiement",
}


def build_db(csv=TELCO_CSV, db=TELCO_DB) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db))
    con.execute("DROP TABLE IF EXISTS clients")
    con.execute(f"""
        CREATE TABLE clients AS
        SELECT * REPLACE (TRY_CAST(NULLIF(TRIM(CAST(TotalCharges AS VARCHAR)), '') AS DOUBLE) AS TotalCharges)
        FROM read_csv('{csv}', header = true, all_varchar = false)""")
    con.close()


def ensure_db():
    if not TELCO_DB.exists():
        build_db()
    return TELCO_DB


if __name__ == "__main__":
    build_db()
    print(duckdb.connect(str(TELCO_DB), read_only=True).execute("DESCRIBE clients").fetchall())
