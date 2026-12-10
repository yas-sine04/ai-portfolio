"""Point d'entrée « models from code » : MLflow charge le modèle depuis ce fichier source, sans pickle."""
import mlflow
from taxi_eta.serving import TaxiEtaModel

mlflow.models.set_model(TaxiEtaModel())
