"""Airflow DAG: local-first Continuous Training loop (F -> T -> I-Batch -> publish)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.datasets import Dataset
from airflow.operators.python import PythonOperator
from airflow.timetables.simple import DatasetTriggeredTimetable

DEFAULT_START = datetime(2026, 2, 1, tzinfo=UTC)
CT_DATASET_URI = "file:///opt/airflow/datasets/ct_pipeline_ready"


def _run_ct(**context: dict[str, Any]) -> dict[str, Any]:
    from banking_fti.orchestration.cli import compose_ct_run
    from banking_fti.orchestration.ct_run import CTRunRequest

    params = context.get("params") or {}
    model_name = params.get("model") or "credit_risk_batch"
    run_mode = params.get("run_mode") or "full"
    trigger_event = params.get("trigger_event") or "manual"
    simulate_drift = bool(params.get("simulate_drift") or False)
    compute_backend = params.get("compute_backend") or "local_cpu"
    executor = params.get("executor") or "local_ct_runner"
    git_sha = params.get("git_sha") or "unknown"
    idempotency_key = params.get("idempotency_key") or "airflow-local-ct-pipeline"
    published_dir = params.get("published_dir") or "artifacts/predictions/credit_risk_batch"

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
    return summary.to_dict()


ct_pipeline_dag = DAG(
    dag_id="ct_pipeline",
    description="Local-first Continuous Training: F -> T -> I-Batch -> publish.",
    schedule=DatasetTriggeredTimetable(datasets=[Dataset(uri=CT_DATASET_URI)]),
    start_date=DEFAULT_START,
    catchup=False,
    tags=["ct"],
)


run_ct_task = PythonOperator(
    task_id="run_ct",
    python_callable=_run_ct,
    dag=ct_pipeline_dag,
    retries=2,
    retry_delay=timedelta(minutes=5),
    execution_timeout=timedelta(hours=2),
)
