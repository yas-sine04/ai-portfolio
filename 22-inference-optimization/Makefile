.PHONY: install data lint test baseline train export validation bench choice test-final test-service figures package image serve service-check clean
PY ?= python
install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"
data:              ## critiques Allociné (Hugging Face, licence MIT)
	bash scripts/get_data.sh
lint:
	ruff check src tests
test:
	$(PY) -m pytest -q
baseline:          ## TF-IDF + régression logistique (C choisi sur la validation)
	$(PY) -m infer_opt baseline | tee reports/baseline.log
train:             ## affinage de DistilCamemBERT sur CPU
	$(PY) -m infer_opt train | tee reports/entrainement.log
export:            ## ONNX, graphe optimisé, INT8 dynamique et statique
	$(PY) -m infer_opt export | tee reports/export.log
validation:        ## chaque variante à chaque troncature (2 000 critiques de validation)
	$(PY) -m infer_opt validation | tee reports/validation.log
bench:             ## latence (machine au repos : un processus neuf par mesure)
	$(PY) -m infer_opt bench | tee reports/latence.log
choice:            ## configuration servie, critère fixé d'avance (validation + latence), avant le test
	$(PY) -m infer_opt choisir | tee reports/choix.log
test-final:        ## exactitude finale sur les 20 000 critiques de test (exige reports/choix.json)
	$(PY) -m infer_opt test | tee reports/test.log
test-service:      ## la configuration retenue sur le test, une critique par appel comme dans le service
	$(PY) -m infer_opt test-service | tee reports/test_service.log
figures:
	$(PY) -m infer_opt figures
package:           ## contexte de l'image : la configuration de reports/choix.json
	$(PY) -m infer_opt package
image: package
	docker build -f serving/Dockerfile -t sentiment-critiques:local serving/build
serve:
	docker run --rm -p 127.0.0.1:8000:8000 sentiment-critiques:local
service-check:     ## service lancé (make serve) : réponses contre le hors-ligne, latence HTTP
	$(PY) -m infer_opt controle-service | tee reports/service.log
clean:
	rm -rf work serving/build
