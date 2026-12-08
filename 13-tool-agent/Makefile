.PHONY: install data benchmark eval-dev eval report demo test
install:
	pip install -e ".[dev]"
data:           ## CSV Telco (projet 01) puis base DuckDB en lecture seule
	bash ../scripts/download_data.sh
	python -m agent.data
benchmark:      ## reconstruit les vérités terrain (SQL exécuté, preuves Wikipédia vérifiées)
	python -m agent.build_benchmark
eval-dev:       ## mise au point du prompt sur les 7 questions de dev (nécessite le serveur LLM)
	python -m agent.evaluate --set dev
eval:           ## évaluation finale sur les 44 questions de test (nécessite le serveur LLM)
	python -m agent.evaluate --set test
report:         ## régénère rapport et figure depuis les exécutions en cache, sans LLM
	python -m agent.evaluate --set test --report-only
demo:
	toolagent
test:
	python -m pytest -q
