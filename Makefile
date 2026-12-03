.PHONY: install lint format-check typecheck test check fetch-data up down notebook feast-ui train serve-batch mlflow airflow clean

install:
	uv sync --extra feature --extra train --extra dev

lint:
	uv run ruff check src tests feature_repo

format-check:
	uv run ruff format --check src tests feature_repo

typecheck:
	uv run mypy src tests feature_repo

test:
	uv run pytest

check: lint format-check typecheck test

fetch-data:
	uv run python -m banking_fti.features.csv_loader --raw-dir data/raw

up:
	docker compose up --build -d

down:
	docker compose down -v

notebook:
	uv run --with jupyter jupyter notebook --notebook-dir=notebooks

feast-ui:
	uv run --with grpcio --with grpcio-health-checking --with grpcio-reflection feast -c feature_repo ui --port 8889

train:
	docker compose --profile batch up --build train

serve-batch:
	docker compose --profile batch up --build serve-batch

mlflow:
	docker compose up -d mlflow

airflow:
	docker compose up --build airflow

clean:
	rm -rf .coverage .pytest_cache .mypy_cache .ruff_cache htmlcov mlruns artifacts || true
	find . -type d -name __pycache__ -prune -exec rm -rf {} + || true
	find . -type d -name .ipynb_checkpoints -prune -exec rm -rf {} + || true
