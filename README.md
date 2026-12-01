# Multi-Model Banking FTI + MLOps Level 2 Platform

Production-oriented banking ML platform combining the [**Hopsworks FTI (Feature / Training / Inference)**](https://www.hopsworks.ai/post/mlops-to-ml-systems-with-fti-pipelines) system architecture with [**Google Cloud MLOps Level 2 (CI / CD / CT)**](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) automation on a **$0.00/month** open-source and free-tier stack.

## Architecture Overview

- **Multi-Model Cross-Feature Reuse:** Both **Batch Credit Risk (`credit_risk_batch` — LightGBM -> ONNX)** and **Real-Time Fraud Detection (`fraud_online` — XGBoost -> ONNX)** consume shared customer profile and strictly causal `t - 1` rolling card-window aggregations from a unified **Feast Feature Store**.
- **Strict FTI Decoupling & Unified Serving:** Training pipelines read point-in-time joins solely from the Feature Store and export models alongside train-split-only preprocessors to **ONNX Runtime** (`<150 MB` serving RSS, zero training libraries in Feature or Inference runtimes).
- **Local-First Reproducibility:** The FTI stack runs with 1-command Docker Compose (Feast Offline Parquet, local MLflow, LightGBM -> ONNX training, ONNX batch inference) with zero cloud credentials. GitHub Actions is a quality gate only; Continuous Training and synchronized rollback are local responsibilities (see issue #53).

## Current Direction

The platform is pivoting to local-first Continuous Training orchestration (Apache Airflow `LocalExecutor` + Feast + MLflow + local serving). The cloud-first Stage 2/4 orchestration path is superseded; see issue #53.

| Area | Status |
| :--- | :--- |
| **Day-0** Banking GitFlow CI, Conventional Branch/Commits, SemVer & Auto-PR Chain | Implemented |
| **Stage 1** Local FTI — `credit_risk_batch` (`F -> T -> I-Batch`, Feast Offline, MLflow, Docker) | Implemented |
| **Local CT orchestration** — Airflow DAGs, local promotion, local rollback | In progress (#54–#61) |
| **Cloud deployment** — Colab/DagsHub/Neon/Render/GitHub Pages | Deferred (design only) |

## CI/CD Posture

GitHub Actions is a quality gate only: branch/commit governance, lint, format check, strict typecheck, offline tests, and non-deploying PR promotion. It does not train, retrain, promote, deploy, or roll back models. Continuous Training and synchronized rollback are local responsibilities; see issue #53.

## GitHub Actions Workflows

- `ci.yml` — quality gate plus feature→develop PR opening.
- `pr-promotion.yml` — non-deploying GitFlow release-flow PR promotion: develop→release, release→main, main→develop.

There is no GitHub Actions CD workflow. Continuous Training, model promotion, deployment and rollback are local responsibilities; see Local CT & Rollback below.

## Local CT & Rollback

Continuous Training and synchronized rollback are local responsibilities. The existing local FTI commands are available now:

```bash
make up          # start the local Feast, MLflow, train and serve-batch stack
make train       # run the Training Pipeline
make serve-batch # run batch inference
make down        # stop the stack
```

The Airflow `LocalExecutor` CT orchestration and local synchronized rollback are being delivered under issue #53 and tickets #54–#61.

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
