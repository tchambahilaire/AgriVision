.PHONY: install dev run test lint format clean

install:
	python -m venv .venv
	.venv/bin/pip install -r requirements-dev.txt

dev:
	.venv/bin/pip install -r requirements-dev.txt

run:
	.venv/bin/python app.py

test:
	.venv/bin/python -m pytest -q

lint:
	.venv/bin/python -m ruff check .

format:
	.venv/bin/python -m ruff format .

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
