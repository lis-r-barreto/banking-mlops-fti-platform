# 0001: Local-First Continuous Training Orchestration with Airflow LocalExecutor

- **Status:** accepted
- **Date:** 2026-12-01
- **References:** Issue #53

## Context and Decision

The platform previously orchestrated Continuous Training (CT), model promotion, and batch deployment through GitHub Actions (`fp-ingest`, `ct-train`, `cd-model`, `rollback`) coupled to Google Colab GPU, DagsHub, Neon, Render, GitHub Pages, and long-lived repository secrets. That cloud-first chain made end-to-end local reproduction and rollback debugging operationally heavy.

We pivoted to a **local-first CT orchestration architecture** powered by **Apache Airflow `LocalExecutor`** inside Docker Compose:

- **Orchestration:** Airflow webserver + scheduler (`LocalExecutor`, Postgres metadata DB) running thin DAGs (`feature_ingest`, `ct_pipeline`, `model_rollback`) over plain-Python orchestration use cases (`src/banking_fti/orchestration/`).
- **Local FTI backends:** Feast Offline Parquet + local registry, local MLflow (`sqlite:////mlflow/mlflow.db` + artifact server), LightGBM -> ONNX training on CPU, ONNX Runtime batch inference, and Nginx (`static-serve`) for local portfolio bundle serving.
- **Triggering:** Manual `workflow`/DAG dispatch and Airflow Dataset-aware triggering (`file:///opt/airflow/datasets/ct_pipeline_ready`), with cron schedules disabled by default and `max_active_runs=1` per DAG.
- **GitHub Actions posture:** Reduced to a non-deploying quality gate (`ci.yml`: governance, `ruff`, `mypy`, offline `pytest`) and GitFlow PR promotion (`pr-promotion.yml`). GitHub Actions never trains, retrains, promotes, deploys, or rolls back models.

## Rollback Baseline Mapping

Two complementary rollback baselines are maintained:

1. **Repository-level baseline (`release/v0.3.1` / tag `v0.3.1`):** Known-good code baseline for repository-level recovery.
2. **Model-level baseline (`@previous` alias):** Synchronized model rollback via the `model_rollback` DAG (or `banking_fti.orchestration` CLI), which restores `@champion <- @previous`, verifies `feature_view_version` compatibility (failing closed on mismatch), and atomically republishes the batch portfolio bundle.

## Considered Options

- **Option A — Continue deepening Stage 2 cloud CD:** Rejected due to credential overhead, external service coupling, and difficulty reproducing promotion/rollback failures locally.
- **Option B — Pure revert to `v0.3.1`:** Rejected because it discards proven rollback/CT building blocks without establishing a runnable local orchestration demo.
- **Option C — Local-first pivot with Airflow `LocalExecutor` (Accepted):** Reuses the tested `F -> T -> I-Batch` modules locally (~5–8 GiB total stack footprint) and keeps cloud/AWS evolution as a future design.
- **Orchestration tooling alternatives:** **Kubeflow Pipelines** requires a Kubernetes cluster (`k3s`/`kind`/`minikube`), which is too heavy for a laptop demo and is reserved for future cloud evolution (EKS/GKE). **Prefect** is viable, but Airflow `LocalExecutor` provides a native local scheduler/webserver/UI and Dataset-aware triggering out of the box.

## Consequences

- Contributors can run the full CT loop and rollback drill on a single machine with zero cloud credentials.
- Open Stage 3/4 cloud tickets (#23, #24, #25, #28, #29) are re-scoped as future local-first work rather than cloud-orchestrated GitHub Actions/Colab/Neon/Render/GitHub Pages deliverables.
- Cloud runtime workflows and multi-model onboarding (`fraud_online` and additional banking cases) remain out of scope for the initial local slice (`credit_risk_batch`).
