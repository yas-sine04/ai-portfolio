.PHONY: install questions review benchmark latency test
install:
	pip install -e ../07-rag-chatbot -e ".[dev]"
questions:      ## nécessite le serveur LLM (make -C ../07-rag-chatbot llm)
	python -m advrag.questions --n 120
review:         ## relecture humaine des questions générées
	python -m advrag.review --reviewer "$(REVIEWER)"
benchmark:
	python -m advrag.benchmark
latency:        ## latence des deux rerankers sur 10 questions
	python -m advrag.probe_latency --n 10
test:
	python -m pytest -q
