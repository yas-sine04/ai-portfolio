.PHONY: install train eval test
install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ../07-rag-chatbot -e ../10-structured-extraction -e ".[dev]"
train:          ## ≈ 1 h sur 4 cœurs CPU
	python -m ft.train
eval:           ## base, few-shot et fine-tuné sur les 120 reçus de test
	python -m ft.evaluate
test:
	python -m pytest -q
