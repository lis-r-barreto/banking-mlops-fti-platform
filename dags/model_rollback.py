"""Airflow DAG: local-first synchronized model rollback."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.datasets import Dataset
from airflow.operators.python import PythonOperator
from airflow.timetables.simple import DatasetTriggeredTimetable

DEFAULT_START = datetime(2026, 2, 1, tzinfo=UTC)
MODEL_ROLLBACK_DATASET_URI = "file:///opt/airflow/datasets/model_rollback"


def _run_rollback(**context: dict[str, Any]) -> dict[str, Any]:
    from banking_fti.orchestration.cli import compose_ct_run
    from banking_fti.orchestration.ct_run import CTRollback, CTRollbackRequest

    params = context.get("params") or {}
    model_name = params.get("model") or "credit_risk_batch"
    expected_feature_view_version = params.get("expected_feature_view_version")
    idempotency_key = params.get("idempotency_key") or "airflow-local-ct-rollback"
    published_dir = params.get("published_dir") or "artifacts/predictions/credit_risk_batch"

    run = compose_ct_run(
        model_name=model_name,
        expected_feature_view_version=expected_feature_view_version,
        idempotency_key=idempotency_key,
        published_dir=published_dir,
    )
    rollback = CTRollback(
        model_registry=run.model_registry,
        inference_scorer=run.scorer,
        published_dir=published_dir,
    )
    result = rollback.rollback(
        CTRollbackRequest(
            model_name=model_name,
            expected_feature_view_version=expected_feature_view_version,
            idempotency_key=idempotency_key,
        )
    )
    return result.to_dict()


model_rollback_dag = DAG(
    dag_id="model_rollback",
    description="Local-first synchronized model rollback via CTRollback.",
    schedule=DatasetTriggeredTimetable(datasets=[Dataset(uri=MODEL_ROLLBACK_DATASET_URI)]),
    start_date=DEFAULT_START,
    catchup=False,
    tags=["ct", "rollback"],
)


rollback_task = PythonOperator(
    task_id="rollback",
    python_callable=_run_rollback,
    dag=model_rollback_dag,
    retries=2,
    retry_delay=timedelta(minutes=5),
    execution_timeout=timedelta(minutes=30),
)
