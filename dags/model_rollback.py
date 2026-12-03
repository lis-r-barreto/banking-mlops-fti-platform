"""Airflow DAG: local-first synchronized model rollback."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.datasets import Dataset
from airflow.models.param import Param
from airflow.operators.python import ExternalPythonOperator

DEFAULT_START = datetime(2026, 2, 1, tzinfo=UTC)
MODEL_ROLLBACK_DATASET_URI = "file:///opt/airflow/datasets/model_rollback"


def _run_rollback(
    params: dict[str, Any] | None = None, run_id: str | None = None
) -> dict[str, Any]:
    import os

    from banking_fti.orchestration.cli import compose_ct_run
    from banking_fti.orchestration.ct_run import CTRollback, CTRollbackRequest

    params = params or {}
    model_name = params.get("model") or "credit_risk_batch"
    expected_feature_view_version = params.get("expected_feature_view_version")
    idempotency_key = params.get("idempotency_key") or run_id or "airflow-local-ct-rollback"
    published_dir = (
        params.get("published_dir")
        or os.environ.get("PREDICTION_OUTPUT_DIR")
        or f"artifacts/predictions/{model_name}"
    )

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
    if result.status == "failed":
        raise RuntimeError(result.error or "Model rollback failed")
    return result.to_dict()


model_rollback_dag = DAG(
    dag_id="model_rollback",
    description="Local-first synchronized model rollback via CTRollback.",
    schedule=[Dataset(uri=MODEL_ROLLBACK_DATASET_URI)],
    start_date=DEFAULT_START,
    catchup=False,
    max_active_runs=1,
    render_template_as_native_obj=True,
    params={
        "model": Param("credit_risk_batch", type="string"),
        "expected_feature_view_version": Param(None, type=["string", "null"]),
    },
    tags=["ct", "rollback"],
)


rollback_task = ExternalPythonOperator(
    task_id="rollback",
    python=os.environ.get("BANKING_FTI_PYTHON", "/home/airflow/banking-fti/.venv/bin/python"),
    python_callable=_run_rollback,
    op_kwargs={"params": "{{ params }}", "run_id": "{{ run_id }}"},
    dag=model_rollback_dag,
    retries=2,
    retry_delay=timedelta(minutes=5),
    execution_timeout=timedelta(minutes=30),
)
