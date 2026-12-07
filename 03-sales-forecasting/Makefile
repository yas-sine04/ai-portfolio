.PHONY: install data backtest test all
install:
	pip install -e ".[dev]"
data:
	bash ../scripts/download_data.sh
backtest:
	python -W ignore -m forecast.backtest
test:
	python -m pytest -q
all: install data backtest test
