.DEFAULT_GOAL := help
.PHONY: help install lint format typecheck test cov check vectors examples snapshots parity site api docker clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## Create the virtualenv with all extras and dev tools
	uv sync --all-extras

lint: ## Ruff lint + format check
	uv run ruff check
	uv run ruff format --check

format: ## Apply ruff fixes and formatting
	uv run ruff check --fix
	uv run ruff format

typecheck: ## mypy --strict
	uv run mypy

test: ## Run the test suite
	uv run pytest

cov: ## Tests with the coverage gate (fail_under = 90)
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck cov ## Everything CI runs for Python

vectors: ## Regenerate site/vectors.json and site/data/*.json from the Python package
	uv run python -m capacity_planner.vectors

examples: ## Regenerate the synthetic format examples in examples/
	uv run python scripts/make_format_examples.py

snapshots: ## Accept changed manifest snapshots (review the diff!)
	UPDATE_SNAPSHOTS=1 uv run pytest -q tests/test_deploy.py

parity: ## JS/Python parity with Node (or open tests_js/parity.html via `make site`)
	node tests_js/parity.mjs

site: ## Serve the repo root; calculator at http://127.0.0.1:8000/site/
	uv run python -m http.server 8000 --bind 127.0.0.1

api: ## Run the HTTP API with OpenAPI docs at http://127.0.0.1:8080/docs
	uv run uvicorn capacity_planner.server:app --host 127.0.0.1 --port 8080

docker: ## Build the API container image
	docker build -t llm-capacity-planner:local .

clean: ## Remove caches and build output
	rm -rf .pytest_cache .mypy_cache .ruff_cache .hypothesis htmlcov .coverage coverage.xml build dist
