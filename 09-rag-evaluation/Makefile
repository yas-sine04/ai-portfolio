.PHONY: install generate annotate judge report test
install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ../07-rag-chatbot -e ../08-advanced-rag -e ".[dev]"
generate:       ## réponses des deux systèmes (nécessite le serveur LLM : make -C ../07-rag-chatbot llm)
	python -m rageval.generate
annotate:       ## annotation de référence d'un échantillon (sans voir le juge)
	python -m rageval.annotate --annotator "$(ANNOTATOR)"
judge:          ## LLM juge : exactitude, pertinence, fidélité
	python -m rageval.judge
report:
	python -m rageval.report
test:
	python -m pytest -q
