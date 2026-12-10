.PHONY: install data dev test-final figures ui predict test all
PY ?= python
install:
	pip install -e ".[dev]"
data:              ## courses TLC janvier à mars 2024 + carte des zones
	bash scripts/get_data.sh
dev:               ## références, ridge, LightGBM, ablations, Optuna ; choix sur février
	$(PY) -m taxi_eta.train dev
test-final:        ## réentraînement sur janvier + février, mars lu une fois, enregistrement du champion
	$(PY) -m taxi_eta.train test
figures:
	$(PY) -m taxi_eta.figures
ui:                ## interface MLflow sur http://127.0.0.1:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
predict:           ## exemple : prédiction avec le modèle « champion » du registre
	$(PY) -m taxi_eta.predict --depart 132 --arrivee 161 --heure "2024-03-12 17:30"
test:
	$(PY) -m pytest -q
all: install data dev test-final figures test
