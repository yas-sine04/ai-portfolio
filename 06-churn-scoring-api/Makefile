.PHONY: install package test serve docker-build docker-run load-test
install:
	pip install -e ../01-churn-prediction -e ../04-churn-explainability -e ".[dev]"
package:          ## copie le modèle entraîné du projet 01
	python scripts/package_model.py
test:
	python -m pytest -q
serve:
	uvicorn app.main:app --reload --port 8000
docker-build:
	cd .. && docker build -f 06-churn-scoring-api/Dockerfile -t churn-api:1.0 .
docker-run:
	docker run --rm -p 8000:8000 churn-api:1.0
load-test:
	python scripts/load_test.py -n 2000 -c 8
