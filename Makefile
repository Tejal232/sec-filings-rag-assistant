.PHONY: install install-ml lint type test test-all serve ingest eval-retrieval eval-full up down clean

PY ?= python3.11

install:
	$(PY) -m pip install -e ".[dev]" -r requirements.txt

install-ml:
	$(PY) -m pip install -e ".[ml]"

lint:
	ruff check src tests
	ruff format --check src tests

type:
	mypy src

test:
	$(PY) -m pytest -q                 # unit + behavior tests, no model weights

test-all:
	$(PY) -m pytest -q -m "slow or not slow"   # includes live EDGAR smoke + integration markers

serve:
	$(PY) -m uvicorn secrag.api.app:create_app --factory --reload --port 8000

ingest:
	$(PY) -m secrag.cli ingest --cik $(CIK) --forms 10-K,10-Q

eval-retrieval:   # runs in CI; fixture corpus + BM25 only, no weights needed
	$(PY) -m secrag.cli evaluate --eval data/eval --mode retrieval --fast

eval-full:        # local only; downloads models on first run
	$(PY) -m secrag.cli evaluate --eval data/eval --mode full

up:
	docker compose --profile local-llm up --build -d

down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info
	find . -name __pycache__ -type d -exec rm -rf {} +
