"""Tier 3 tests for the Airflow LocalExecutor CT orchestration DAGs."""

from __future__ import annotations

import importlib.util
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("airflow")

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]

_CT_DAG_FILE = _REPO_ROOT / "dags" / "ct_pipeline.py"
_ROLLBACK_DAG_FILE = _REPO_ROOT / "dags" / "model_rollback.py"
_FEATURE_INGEST_DAG_FILE = _REPO_ROOT / "dags" / "feature_ingest.py"


def _load_dag_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ct_pipeline_dag_is_dataset_scheduled_with_run_task() -> None:
    module = _load_dag_module(_CT_DAG_FILE)
    dag = module.ct_pipeline_dag
    assert dag.dag_id == "ct_pipeline"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert {"model", "run_mode", "simulate_drift"}.issubset(set(dag.params.keys()))
    timetable = dag.timetable
    assert timetable is not None
    task = dag.get_task("run_ct")
    assert task.retries == 2
    assert task.retry_delay == timedelta(minutes=5)
    assert task.execution_timeout is not None
    assert module.CT_DATASET_URI.startswith("file:///")


def test_model_rollback_dag_is_dataset_scheduled_with_rollback_task() -> None:
    module = _load_dag_module(_ROLLBACK_DAG_FILE)
    dag = module.model_rollback_dag
    assert dag.dag_id == "model_rollback"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert {"model", "expected_feature_view_version"}.issubset(set(dag.params.keys()))
    timetable = dag.timetable
    assert timetable is not None
    task = dag.get_task("rollback")
    assert task.retries == 2
    assert task.retry_delay == timedelta(minutes=5)
    assert task.execution_timeout is not None
    assert module.MODEL_ROLLBACK_DATASET_URI.startswith("file:///")


def test_feature_ingest_dag_emits_ct_dataset_outlet() -> None:
    ct_module = _load_dag_module(_CT_DAG_FILE)
    ingest_module = _load_dag_module(_FEATURE_INGEST_DAG_FILE)
    dag = ingest_module.feature_ingest_dag
    assert dag.dag_id == "feature_ingest"
    assert dag.catchup is False
    assert dag.max_active_runs == 1
    assert {"model", "simulate_drift"}.issubset(set(dag.params.keys()))
    task = dag.get_task("ingest_features")
    assert task.retries == 2
    assert task.execution_timeout is not None
    assert any(outlet.uri == ct_module.CT_DATASET_URI for outlet in task.outlets)


def test_airflow_compose_references_local_dataset_dags_folder() -> None:
    compose = yaml.safe_load((_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    airflow_service = compose["services"]["airflow"]
    assert "/opt/airflow/dags" in str(airflow_service["volumes"])
