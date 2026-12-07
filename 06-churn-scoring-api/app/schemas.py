"""Schémas d'entrée/sortie : la validation stricte protège le modèle des données invalides."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "customer_id": "7590-VHVEG", "gender": "Female", "senior_citizen": False, "partner": "Yes",
        "dependents": "No", "tenure": 1, "phone_service": "No", "multiple_lines": "No phone service",
        "internet_service": "DSL", "online_security": "No", "online_backup": "Yes",
        "device_protection": "No", "tech_support": "No", "streaming_tv": "No", "streaming_movies": "No",
        "contract": "Month-to-month", "paperless_billing": "Yes", "payment_method": "Electronic check",
        "monthly_charges": 29.85, "total_charges": 29.85}})

    customer_id: str | None = Field(None, max_length=64, description="Identifiant (renvoyé tel quel)")
    gender: Literal["Male", "Female"]
    senior_citizen: bool
    partner: YesNo
    dependents: YesNo
    tenure: int = Field(..., ge=0, le=120, description="Ancienneté en mois")
    phone_service: YesNo
    multiple_lines: Literal["Yes", "No", "No phone service"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: YesNoNoInternet
    online_backup: YesNoNoInternet
    device_protection: YesNoNoInternet
    tech_support: YesNoNoInternet
    streaming_tv: YesNoNoInternet
    streaming_movies: YesNoNoInternet
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: YesNo
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)",
                            "Credit card (automatic)"]
    monthly_charges: float = Field(..., gt=0, le=1000)
    total_charges: float | None = Field(None, ge=0, description="Si absent : tenure x monthly_charges")

    @model_validator(mode="after")
    def check_consistency(self) -> "Customer":
        no_internet = self.internet_service == "No"
        services = [self.online_security, self.online_backup, self.device_protection, self.tech_support,
                    self.streaming_tv, self.streaming_movies]
        if no_internet != all(s == "No internet service" for s in services):
            raise ValueError("Les services internet doivent valoir 'No internet service' "
                             "si et seulement si internet_service = 'No'")
        if (self.phone_service == "No") != (self.multiple_lines == "No phone service"):
            raise ValueError("multiple_lines doit valoir 'No phone service' si et seulement si phone_service = 'No'")
        return self


class Reason(BaseModel):
    concept: str
    feature: str
    direction: Literal["augmente", "diminue"]
    impact_log_odds: float
    text: str


class Prediction(BaseModel):
    customer_id: str | None
    churn_probability: float = Field(..., ge=0, le=1)
    risk_level: Literal["faible", "moyen", "élevé"]
    contact_recommended: bool = Field(..., description="Probabilité >= seuil qui maximise le profit")
    threshold: float
    reasons: list[Reason] | None = None
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)
    explain: bool = False


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    n_contact_recommended: int


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    threshold: float
    features: list[str]
    test_metrics: dict
    trained_at: str | None
