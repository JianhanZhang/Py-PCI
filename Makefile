PYTHON ?= python3

.PHONY: install dev setup test

install:
	$(PYTHON) -m pip install .

dev:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest tests/ 