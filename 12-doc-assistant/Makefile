.PHONY: install run regression test docker-up docker-down
install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ../07-rag-chatbot -e ../08-advanced-rag -e ".[dev]"
run:            ## API + interface sur http://localhost:8000 (nécessite le serveur LLM)
	uvicorn docassist.api:app --host 0.0.0.0 --port 8000
regression:     ## test de bout en bout contre le vrai système, code de sortie 1 en cas de régression
	python -m docassist.regression
test:
	python -m pytest -q
docker-up:
	docker compose up -d --build
docker-down:
	docker compose down
