.PHONY: install lint test ci validate bootstrap train gate image smoke promote scenarios figures act clean
PY ?= python
TAG ?= local
install:
	pip install -e ../19-experiment-tracking -e ".[dev]"
lint:
	ruff check src tests scripts
test:
	$(PY) -m pytest -q
validate:          ## contrat de données sur les mois du candidat et de la porte
	for m in 2024-02 2024-03 2024-04; do $(PY) -m model_ci validate-data --mois $$m || exit 1; done
bootstrap:
	$(PY) -m model_ci bootstrap
train:
	$(PY) -m model_ci train --mois 2024-02,2024-03
gate:
	$(PY) -m model_ci gate --mois 2024-04
image:             ## exporte le candidat du registre et construit l'image de service
	$(PY) -m model_ci export --alias candidat
	docker build -f serving/Dockerfile -t duree-course-taxi:$(TAG) .
smoke:
	docker rm -f ci-smoke 2>/dev/null || true
	docker run -d --name ci-smoke -p 8000:8000 duree-course-taxi:$(TAG)
	until [ "$$(docker inspect -f '{{.State.Health.Status}}' ci-smoke)" = healthy ]; do sleep 2; done
	$(PY) -m model_ci smoke --url http://127.0.0.1:8000; s=$$?; docker rm -f ci-smoke; exit $$s
promote:
	$(PY) -m model_ci promote
ci: lint test validate bootstrap train gate image smoke promote   ## tout le pipeline, comme la CI
scenarios:         ## évaluation du pipeline : porte v1 (≈ 1 h 30), porte v2 (≈ 50 min), contrat v2 (≈ 3 min)
	$(PY) scripts/scenarios.py
	$(PY) scripts/scenarios.py --porte-v2
	$(PY) scripts/scenarios.py --contrat-v2
figures:
	$(PY) scripts/figures.py
act:               ## le vrai workflow GitHub Actions, exécuté localement avec act (voir README)
	cd .. && act workflow_dispatch -W .github/workflows/model-cicd.yml -P ubuntu-latest=act-runner-py313:local \
	  --pull=false --bind --network host --artifact-server-path /tmp/act-artifacts
clean:
	rm -rf ci_out ci_registry serving/model mlflow.db mlartifacts
