.PHONY: install lint format-check typecheck test check fetch-data up down notebook feast-ui train serve-batch mlflow

install:
	uv sync --extra feature --extra train --extra dev

lint:
	uv run ruff check src tests feature_repo .github/scripts

format-check:
	uv run ruff format --check src tests feature_repo .github/scripts

typecheck:
	uv run mypy src tests feature_repo .github/scripts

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
	docker compose up --build train

serve-batch:
	docker compose up --build serve-batch

mlflow:
	docker compose up -d mlflow
