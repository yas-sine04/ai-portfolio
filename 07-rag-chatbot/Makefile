.PHONY: install data llm index ask demo-eval baseline compare app test
install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"
data:
	bash ../scripts/download_data.sh
llm:            ## serveur LLM local (llama.cpp, API compatible OpenAI) sur le port 8080
	bash ../scripts/start_llm.sh
index:
	python -m rag.index
ask:
	python -m rag.ask "$(Q)"
demo-eval:
	python -m rag.demo_eval
baseline:       ## même LLM sans récupération (comparaison)
	python -m rag.baseline_no_rag
compare:        ## figure RAG vs sans RAG (relectures dans reports/)
	python -m rag.compare
app:
	streamlit run src/rag/app.py
test:
	python -m pytest -q
