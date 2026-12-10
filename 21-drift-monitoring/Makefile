.PHONY: install lint test test-alertes bootstrap replay analyse policies figures export image backfill up demo down clean
PY ?= python
PROM = prom/prometheus:v3.5.0
install:
	pip install -e ../19-experiment-tracking -e ../20-model-cicd -e ".[dev]"
lint:
	ruff check src tests scripts
test:
	$(PY) -m pytest -q
test-alertes:      ## tests unitaires des règles d'alerte Prometheus
	docker run --rm --entrypoint promtool -v $(CURDIR)/monitoring/prometheus:/p:ro $(PROM) check rules /p/rules/alertes.yml
	docker run --rm --entrypoint promtool -w /p/tests -v $(CURDIR)/monitoring/prometheus:/p:ro $(PROM) test rules alertes_test.yml
bootstrap:         ## champion surveillé : janvier-février 2024, enregistré dans work/mlflow.db
	$(PY) -m drift_monitor bootstrap
replay:            ## 4 semaines de contrôle + 91 semaines de production (environ 15 min)
	$(PY) -m drift_monitor replay | tee reports/rejeu.log
analyse:
	$(PY) -m drift_monitor analyse > /dev/null
policies:          ## 4 politiques de réentraînement (reprend où elle s'est arrêtée : modèles gardés dans work/politiques)
	$(PY) -m drift_monitor policies | tee reports/politiques.log
figures:
	$(PY) -m drift_monitor figures
	$(PY) scripts/dashboard.py
export:
	$(PY) -m drift_monitor export
image: export
	docker build -f monitoring/service/Dockerfile -t duree-course-suivi:local monitoring/service/build
backfill:          ## historique hebdomadaire du rejeu → blocs Prometheus
	$(PY) -m drift_monitor backfill
	rm -rf work/prometheus && mkdir -p work/prometheus && chmod a+rwx work/prometheus   # promtool tourne en « nobody »
	docker run --rm --entrypoint promtool -v $(CURDIR)/work:/w $(PROM) tsdb create-blocks-from openmetrics /w/historique.om /w/prometheus
	chmod -R a+rwX work/prometheus
up:
	cd monitoring && docker compose up -d
demo:              ## trafic réel : une semaine de mars 2024, puis une semaine en alerte (voir README)
	$(PY) -m drift_monitor loadgen --semaine 2024-03-11 --minutes 6
	$(PY) -m drift_monitor loadgen --semaine $(SEMAINE_ALERTE) --minutes 15
down:             ## le mot de passe Grafana n'est exigé qu'au démarrage
	cd monitoring && GRAFANA_ADMIN_PASSWORD=$${GRAFANA_ADMIN_PASSWORD:-inutile} docker compose down
clean:
	rm -rf work monitoring/service/build
