PYTHON ?= python3

.PHONY: install dev test

install:
	$(PYTHON) -m pip install ".[test,demo,docs]"

dev:
	$(PYTHON) -m pip install -e ".[test,demo,docs]"

test:
	$(PYTHON) -m pytest tests/