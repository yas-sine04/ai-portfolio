.PHONY: install data lint test validation test-final export figures serve clean
PY ?= python
install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"
data:              ## Amazon Reviews 2023, jeux vidéo (5-core, découpage temporel) et métadonnées
	bash scripts/get_data.sh
lint:
	ruff check src tests
test:
	$(PY) -m pytest -q
validation:        ## grilles sur la période valid (choix sur NDCG@10)
	$(PY) -m recsys validation | tee reports/validation.log
test-final:        ## configurations choisies, réapprises sur train + valid, mesurées une fois sur test
	$(PY) -m recsys test | tee reports/test.log
export:            ## artefacts du service (toutes les périodes)
	$(PY) -m recsys export
figures:
	$(PY) -m recsys figures
serve:
	RECSYS_ARTIFACTS=work/service uvicorn recsys.service:app --host 127.0.0.1 --port 8000
clean:
	rm -rf work
