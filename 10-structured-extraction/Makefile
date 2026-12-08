.PHONY: install data eval eval-dev test
install:
	pip install -e ../07-rag-chatbot -e ".[dev]"
data:
	bash ../scripts/download_data.sh
eval-dev:       ## mise au point sur les 30 reçus de dev
	python -m extract.evaluate --split dev
eval:           ## évaluation finale sur les 120 reçus de test (nécessite le serveur LLM)
	python -m extract.evaluate --split test
test:
	python -m pytest -q
