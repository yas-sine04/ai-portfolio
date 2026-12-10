.PHONY: install data test serve split eval-dev eval-test report figures docker
install:
	pip install -e ".[dev]"
data:            ## BIRD Mini-Dev : questions (Hugging Face) + bases SQLite (archive officielle, 800 Mo)
	bash scripts/get_bird.sh
test:
	python -m pytest -q
serve:           ## API + interface web sur http://127.0.0.1:8000 (serveur LLM requis)
	uvicorn analyst.api:app --port 8000
split:
	python -m analyst.evaluate split
eval-dev:        ## référence officielle, agent et ablations sur les 99 questions de dev
	for s in officiel agent agent_sans_valeurs; do python -m analyst.evaluate run --split dev --system $$s; done
	python -m analyst.evaluate derive --split dev
	python -m analyst.evaluate report --split dev
eval-test:       ## référence officielle et agent sur 160 questions de test (tirées avant tout essai)
	for s in officiel agent; do python -m analyst.evaluate run --split test_eval --system $$s; done
	python -m analyst.evaluate report --split test_eval
report:
	python -m analyst.evaluate report --split dev && python -m analyst.evaluate report --split test_eval
figures:
	python -m analyst.figures
docker:
	docker build -t data-analyst-agent .
