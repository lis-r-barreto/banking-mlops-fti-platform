FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/

WORKDIR /app

ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra feature

COPY src ./src
COPY feature_repo ./feature_repo

RUN uv sync --frozen --no-dev --no-editable --extra feature

CMD ["sh", "-c", "feast -c /app/feature_repo apply && python -m banking_fti.features.pipeline --repo-path /app/feature_repo --data-dir /app/feature_repo/data"]
