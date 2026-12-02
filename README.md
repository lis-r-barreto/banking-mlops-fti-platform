# Multi-Model Banking FTI + MLOps Level 2 Platform

Production-oriented banking ML platform combining the [**Hopsworks FTI (Feature / Training / Inference)**](https://www.hopsworks.ai/post/mlops-to-ml-systems-with-fti-pipelines) system architecture with [**Google Cloud MLOps Level 2 (CI / CD / CT)**](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) automation on a **$0.00/month** open-source and free-tier stack.

## Architecture Overview

- **Multi-Model Cross-Feature Reuse:** Both **Batch Credit Risk (`credit_risk_batch` — LightGBM -> ONNX)** and **Real-Time Fraud Detection (`fraud_online` — XGBoost -> ONNX)** consume shared customer profile and strictly causal `t - 1` rolling card-window aggregations from a unified **Feast Feature Store**.
- **Strict FTI Decoupling & Unified Serving:** Training pipelines read point-in-time joins solely from the Feature Store and export models alongside train-split-only preprocessors to **ONNX Runtime** (`<150 MB` serving RSS, zero training libraries in Feature or Inference runtimes).
- **Local-First Reproducibility:** The FTI stack runs with 1-command Docker Compose (Feast Offline Parquet, local MLflow, LightGBM -> ONNX training, ONNX batch inference) with zero cloud credentials. GitHub Actions is a quality gate only; Continuous Training and synchronized rollback are local responsibilities (see issue #53).

## Current Direction

The platform uses a local-first Continuous Training orchestration architecture (Apache Airflow `LocalExecutor` + Feast + MLflow + local Nginx bundle serving). The earlier cloud-first Stage 2/4 orchestration path is superseded; see [ADR 0001](docs/adr/0001-local-first-ct-orchestration.md) and issue #53.

| Area | Status |
| :--- | :--- |
| **Day-0** Banking GitFlow CI, Conventional Branch/Commits, SemVer & Auto-PR Chain | Implemented |
| **Stage 1** Local FTI — `credit_risk_batch` (`F -> T -> I-Batch`, Feast Offline, MLflow, Docker) | Implemented |
| **Local CT orchestration** — Airflow `LocalExecutor` DAGs, local promotion, synchronized rollback | Implemented (#53–#61) |
| **Cloud deployment** — AWS / Kubeflow future evolution | Deferred (design only) |

## CI/CD Posture

GitHub Actions is a quality gate only: branch/commit governance, lint, format check, strict typecheck, offline tests, and non-deploying PR promotion. It does not train, retrain, promote, deploy, or roll back models. Continuous Training and synchronized rollback are local responsibilities; see issue #53.

## GitHub Actions Workflows

- `ci.yml` — quality gate plus feature→develop PR opening.
- `pr-promotion.yml` — non-deploying GitFlow release-flow PR promotion: develop→release, release→main, main→develop.

There is no GitHub Actions CD workflow. Continuous Training, model promotion, deployment and rollback are local responsibilities; see [Local Quickstart](#local-quickstart-zero-cloud-credentials) below.

## Local Quickstart (Zero Cloud Credentials)

### 1. Start the Local Stack

```bash
make up          # Start Airflow (8080), MLflow (5000), static-serve (8081), Feast & FTI services
```

Local UIs and outputs:

- **Airflow UI (`LocalExecutor`):** `http://localhost:8080` (`ct_pipeline`, `feature_ingest`, `model_rollback` — schedules disabled by default)
- **MLflow UI & Registry:** `http://localhost:5000`
- **Published Batch Bundle:** `http://localhost:8081/predictions/credit_risk_batch/portfolio_report.html`
- **Feast UI (optional):** `make feast-ui` (`http://localhost:8889`)

### 2. One-Command CT Run

Run the full local CT loop (`F -> T -> validate -> promote @champion -> I-Batch -> publish`) inside the Docker Compose stack (updating MLflow at `localhost:5000` and Nginx at `localhost:8081`) or standalone via the local Python CLI:

```bash
# In the Docker Compose stack (unpause once in Airflow UI or CLI before triggering)
docker compose exec airflow airflow dags unpause ct_pipeline
docker compose exec airflow airflow dags trigger ct_pipeline

# Or standalone on the host (writes to ./artifacts/predictions and mlruns_local/)
uv run python -m banking_fti.orchestration run --model credit_risk_batch --mode full
```

To refresh features only and emit the Airflow dataset signal (`ct_pipeline_ready`) that triggers `ct_pipeline`:

```bash
docker compose exec airflow airflow dags unpause feature_ingest
docker compose exec airflow airflow dags trigger feature_ingest
```

For a standalone host-only feature refresh without Airflow:

```bash
uv run python -m banking_fti.orchestration run --model credit_risk_batch --mode features_only
```

### 3. Synchronized Rollback Drill

Restore `@champion <- @previous`, verify `feature_view_version` compatibility (failing closed on mismatch), and atomically republish the batch bundle:

```bash
# In the Docker Compose stack
docker compose exec airflow airflow dags unpause model_rollback
docker compose exec airflow airflow dags trigger model_rollback

# Or standalone on the host
uv run python -m banking_fti.orchestration rollback --model credit_risk_batch
```

Repository-level rollback baseline: `release/v0.3.1` (`v0.3.1`). Model-level rollback baseline: `@previous`. See [ADR 0001](docs/adr/0001-local-first-ct-orchestration.md).

```bash
make down        # Stop the stack and remove local volumes
```

## Banking GitFlow & Contributor Rules

All contributors and automated agents follow strict English **Gitflow**, **Conventional Branch 1.0.0**, **Conventional Commits 1.0.0**, and **Semantic Versioning 2.0.0**:

- **Local development:** Exclusively on `feature/<kebab-case-description>` branches cut from `develop`.
- **Commit headers & PR titles:** `<type>[optional scope][!]: <description>` in lowercase imperative English (`<= 72` chars, no trailing period).
- **Automated PR promotion (manual merge mandatory):**
  1. `push` to `feature/*` -> `ci.yml` -> auto-opens PR `feature/* -> develop` (manual merge).
  2. Merge to `develop` -> `pr-promotion.yml` -> auto-opens PR `develop -> release/vX.Y.Z` (manual merge).
  3. Merge to `release/vX.Y.Z` -> `pr-promotion.yml` -> auto-opens PR `release/vX.Y.Z -> main` (manual merge).
  4. Merge to `main` -> `pr-promotion.yml` -> auto-opens back-merge PR `main -> develop` (manual merge).

### GitHub Repository Settings & Branch Protection

- **Actions PR permissions:** Enable **Allow GitHub Actions to create and approve pull requests** under **Settings -> Actions -> General -> Workflow permissions**.
- **No auto-merge:** Disable **Allow auto-merge** under **Settings -> General -> Pull Requests** so every promotion PR requires manual human review and merge.
- **Branch protections / rulesets:**
  - `develop`: require PRs, require `Governance, Lint, Typecheck & Tests` (`ci.yml`), block direct/force pushes.
  - `release/v*`: require PRs (`develop -> release/vX.Y.Z`), require `Governance, Lint, Typecheck & Tests`, grant automation ruleset bypass to create `release/vX.Y.Z` from `main`, and delete merged release branches.
  - `main`: require PRs (`release/vX.Y.Z -> main`), require `Governance, Lint, Typecheck & Tests`, block direct/force pushes.

## Local Development

```bash
make install   # Install package + dev dependencies with uv
make check     # Run ruff lint, ruff format check, strict mypy, and offline pytest
make test      # Run the offline pytest suite in parallel (pytest-xdist)
```

## Architectural References

- **Hopsworks FTI Architecture:** [From MLOps to ML Systems with Feature/Training/Inference Pipelines](https://www.hopsworks.ai/post/mlops-to-ml-systems-with-fti-pipelines)
- **Google Cloud MLOps Level 2:** [MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
