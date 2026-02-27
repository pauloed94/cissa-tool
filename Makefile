PYTHON ?= python3

.PHONY: lint
lint:
	$(PYTHON) -m ruff check cissa_tool core methods scripts tests

.PHONY: typecheck
typecheck:
	$(PYTHON) -m mypy cissa_tool core methods scripts

.PHONY: test
test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py"

.PHONY: quality
quality: lint typecheck test
