"""Airflow DAG: local-first Continuous Training loop (F -> T -> I-Batch -> publish)."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.datasets import Dataset
from airflow.models.param import Param
from airflow.operators.python import ExternalPythonOperator

DEFAULT_START = datetime(2026, 2, 1, tzinfo=UTC)
CT_DATASET_URI = "file:///opt/airflow/datasets/ct_pipeline_ready"


def _run_ct(params: dict[str, Any] | None = None, run_id: str | None = None) -> dict[str, Any]:
    import os

    from banking_fti.orchestration.cli import compose_ct_run
    from banking_fti.orchestration.ct_run import CTRunRequest

    params = params or {}
    model_name = params.get("model") or "credit_risk_batch"
    run_mode = params.get("run_mode") or "full"
    trigger_event = params.get("trigger_event") or "manual"
    simulate_drift = bool(params.get("simulate_drift") or False)
    compute_backend = params.get("compute_backend") or "local_cpu"
    executor = params.get("executor") or "local_ct_runner"
    git_sha = params.get("git_sha") or "unknown"
    idempotency_key = params.get("idempotency_key") or run_id or "airflow-local-ct-pipeline"
    published_dir = (
        params.get("published_dir")
        or os.environ.get("PREDICTION_OUTPUT_DIR")
        or f"artifacts/predictions/{model_name}"
    )
    num_customers = int(params.get("num_customers") or 150)
    seed = int(params.get("seed") or 42)

    run = compose_ct_run(
        model_name=model_name,
        run_mode=run_mode,
        trigger_event=trigger_event,
        simulate_drift=simulate_drift,
        compute_backend=compute_backend,
        executor=executor,
        git_sha=git_sha,
        idempotency_key=idempotency_key,
        published_dir=published_dir,
        num_customers=num_customers,
        seed=seed,
    )
    summary = run.run(
        CTRunRequest(
            model_name=model_name,
            run_mode=run_mode,
            trigger_event=trigger_event,
            simulate_drift=simulate_drift,
            compute_backend=compute_backend,
            git_sha=git_sha,
        )
    )
    if summary.status == "failed":
        raise RuntimeError(summary.error or "CT run failed")
    return summary.to_dict()


ct_pipeline_dag = DAG(
    dag_id="ct_pipeline",
    description="Local-first Continuous Training: F -> T -> I-Batch -> publish.",
    schedule=[Dataset(uri=CT_DATASET_URI)],
    start_date=DEFAULT_START,
    catchup=False,
    max_active_runs=1,
    render_template_as_native_obj=True,
    params={
        "model": Param("credit_risk_batch", type="string"),
        "run_mode": Param("full", type="string", enum=["full", "features_only"]),
        "simulate_drift": Param(False, type="boolean"),
    },
    tags=["ct"],
)


run_ct_task = ExternalPythonOperator(
    task_id="run_ct",
    python=os.environ.get("BANKING_FTI_PYTHON", "/home/airflow/banking-fti/.venv/bin/python"),
    python_callable=_run_ct,
    op_kwargs={"params": "{{ params }}", "run_id": "{{ run_id }}"},
    dag=ct_pipeline_dag,
    retries=2,
    retry_delay=timedelta(minutes=5),
    execution_timeout=timedelta(hours=2),
)
