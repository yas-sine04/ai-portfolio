.PHONY: install lint test test-alertes dashboard secrets image up ingestion liberation initialisation demo status rollback down clean
PY ?= python
PROM = prom/prometheus:v3.5.0
COMPOSE = docker compose -f deploy/docker-compose.yml
MOIS ?= 2024-01 2024-02 2024-03 2024-09 2024-10 2024-11 2024-12 2025-10 2025-11 2025-12
DOCKER_BUILD = DOCKER_BUILDKIT=1 docker build
# Derrière un proxy à certificat interne : make image BUILD_ARGS="--secret id=proxy_ca,src=/chemin/ca.crt ..."
BUILD_ARGS ?=

install:
	pip install -e ../19-experiment-tracking -e ../20-model-cicd -e ".[dev]"
lint:
	ruff check src tests scripts
test:
	$(PY) -m pytest -q
test-alertes:      ## tests unitaires des règles d'alerte Prometheus
	docker run --rm --entrypoint promtool -v $(CURDIR)/deploy/prometheus:/p:ro $(PROM) check rules /p/rules/alertes.yml
	docker run --rm --entrypoint promtool -w /p/tests -v $(CURDIR)/deploy/prometheus:/p:ro $(PROM) test rules alertes_test.yml
dashboard:
	$(PY) scripts/dashboard.py
secrets:           ## deploy/.env et deploy/secrets/ (jamais versionnés)
	bash scripts/secrets.sh
image:
	bash scripts/stage_image.sh
	$(DOCKER_BUILD) $(BUILD_ARGS) -f deploy/Dockerfile -t plateforme-ml:local deploy/build
up:
	$(COMPOSE) up -d
ingestion:         ## contrat de données puis dépôt des mois dans le lac
	$(COMPOSE) run --rm ingestion python -m mlplatform ingerer $(MOIS)
liberation:        ## sortie de quarantaine décidée par un opérateur : make liberation MOIS=2025-10 MOTIF="..."
	@test -n "$(MOTIF)" || (echo "MOTIF obligatoire" && exit 1)
	$(COMPOSE) run --rm ingestion python -m mlplatform liberer $(MOIS) --motif "$(MOTIF)"
initialisation:    ## premier champion (janvier-février 2024)
	$(COMPOSE) run --rm initialisation
demo:              ## rejeu : une semaine normale, puis deux semaines dégradées (voir README)
	PY=$(PY) bash scripts/demo.sh
status:
	$(COMPOSE) exec controleur python -m mlplatform statut
rollback:
	$(COMPOSE) exec controleur python -m mlplatform retour-arriere
down:
	$(COMPOSE) down
clean:
	$(COMPOSE) down -v
	rm -rf work deploy/build
