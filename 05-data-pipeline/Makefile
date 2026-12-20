# Nécessite Python 3.10-3.12 (dbt ne supporte pas encore toutes les versions récentes)
.PHONY: install data run full-refresh test docs
install:
	pip install -e ".[dev]"
data:
	bash ../scripts/download_data.sh
run:
	python -m pipeline.run
full-refresh:
	python -m pipeline.run --full-refresh
test:
	python -m pytest -q
docs:
	cd retail_dw && RETAIL_DW_PATH=../../data/processed/retail_dw.duckdb dbt docs generate --profiles-dir . && dbt docs serve --profiles-dir . --port 8081
