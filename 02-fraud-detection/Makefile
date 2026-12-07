.PHONY: install data train test all
install:
	pip install -e ".[dev]"
data:
	bash ../scripts/download_data.sh
train:
	python -W ignore -m fraud.train
test:
	python -m pytest -q
all: install data train test
