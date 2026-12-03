"""Tier 2 tests for the local CT runner CLI composition root."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import banking_fti.orchestration.cli as cli_module
from banking_fti.adapters.feast_store import FeastFeatureStore
from banking_fti.adapters.in_memory import InMemoryFeatureStore
from banking_fti.adapters.in_memory_model_registry import InMemoryModelRegistry
from banking_fti.adapters.mlflow_registry import MlflowModelRegistry
from banking_fti.core.contracts import RawBankingBatch
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.features.simulator import BankingEventSimulator, SimulatorConfig
from banking_fti.orchestration.ct_run import (
    CTRollbackRequest,
    CTRollbackResult,
    CTRun,
    CTRunRequest,
    CTRunStatus,
    CTRunSummary,
    InMemoryRunSummaryStore,
    StageRecord,
)
from banking_fti.training.gates import CreditRiskGateConfig
from banking_fti.training.pipeline import TrainingPipeline

pytest.importorskip("lightgbm")


class _FakeClock:
    def __init__(self) -> None:
        self._now = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        current = self._now
        self._now = self._now + timedelta(milliseconds=25)
        return current


def _batch_source(_request: CTRunRequest) -> RawBankingBatch:
    simulator = BankingEventSimulator(SimulatorConfig(num_customers=180, backfill_days=90, seed=42))
    return simulator.generate_backfill(end_time=datetime(2026, 2, 1, 0, 0, tzinfo=UTC))


_PERMISSIVE_GATE = CreditRiskGateConfig(
    min_roc_auc=0.0,
    min_default_recall=0.0,
    max_brier_score=1.1,
    max_onnx_diff=1.0,
    min_cohort_recall=0.0,
    max_cohort_recall_gap=1.1,
    min_slice_samples=1,
)


def _summary(status: CTRunStatus) -> CTRunSummary:
    return CTRunSummary(
        run_id="run-1",
        idempotency_key="idem-1",
        model_name="credit_risk_batch",
        run_mode="full",
        trigger_event="manual",
        simulate_drift=False,
        compute_backend="local_cpu",
        git_sha="abc1234",
        status=status,
        started_at="2026-02-01T00:00:00+00:00",
        ended_at="2026-02-01T00:00:01+00:00",
        duration_ms=1000,
        stages=(
            StageRecord(
                name="features",
                status="succeeded",
                started_at="2026-02-01T00:00:00+00:00",
                ended_at="2026-02-01T00:00:00+00:00",
                duration_ms=1,
            ),
        ),
    )


def _fake_ct_run(summary: CTRunSummary) -> CTRun:
    class _FakeCTRun(CTRun):
        def run(self, _request: CTRunRequest) -> CTRunSummary:
            return summary

    return _FakeCTRun(
        feature_pipeline=FeaturePipeline(feature_store=InMemoryFeatureStore(), clock=_FakeClock()),
        training_pipeline=TrainingPipeline(
            feature_store=InMemoryFeatureStore(),
            model_registry=InMemoryModelRegistry(),
            model_name="credit_risk_batch",
        ),
        batch_source=_batch_source,
        model_registry=InMemoryModelRegistry(),
        feature_store=InMemoryFeatureStore(),
        clock=_FakeClock(),
        summary_store=InMemoryRunSummaryStore(),
    )


def test_compose_ct_run_full_local_loop_runs_ct_loop_and_publishes(tmp_path: Path) -> None:
    feast_store = FeastFeatureStore(tmp_path / "feast_repo", data_dir=tmp_path / "feast_data")
    registry = MlflowModelRegistry(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        experiment_name="banking_fti_ct",
        environment="local",
        artifact_cache_dir=tmp_path / "train_cache",
    )
    run = cli_module.compose_ct_run(
        feature_store=feast_store,
        model_registry=registry,
        training_pipeline=TrainingPipeline(
            feature_store=feast_store,
            model_registry=registry,
            model_name="credit_risk_batch",
            gate_config=_PERMISSIVE_GATE,
            artifact_dir=tmp_path / "models",
            compute_backend="local_cpu",
            executor="local_ct_runner",
            cloud_metadata={
                "cloud_provider": "local",
                "trigger_event": "manual",
                "workflow_run_id": "ct-cli-full-1",
            },
        ),
        published_dir=tmp_path / "published",
        repo_path=tmp_path / "feast_repo",
        data_dir=tmp_path / "feast_data",
        data_source="simulator",
        num_customers=180,
        backfill_days=90,
        seed=42,
        compute_backend="local_cpu",
        executor="local_ct_runner",
        trigger_event="manual",
        idempotency_key="ct-cli-full-1",
    )

    summary = run.run(
        CTRunRequest(
            model_name="credit_risk_batch",
            run_mode="full",
            trigger_event="manual",
            simulate_drift=False,
            compute_backend="local_cpu",
            git_sha="abc1234",
        )
    )

    assert summary.status == "promoted"
    champion = registry.get_champion("credit_risk_batch")
    assert champion is not None
    assert champion.compute_backend == "local_cpu"
    assert champion.executor == "local_ct_runner"
    assert champion.cloud_provider == "local"
    assert champion.cloud_trigger_event == "manual"
    assert summary.bundle_path is not None
    assert Path(str(summary.bundle_path)).is_dir()


def test_compose_ct_run_features_only_mode_skips_training_and_promotion(tmp_path: Path) -> None:
    feast_store = FeastFeatureStore(tmp_path / "feast_repo", data_dir=tmp_path / "feast_data")
    registry = MlflowModelRegistry(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        experiment_name="banking_fti_ct",
        environment="local",
    )
    run = cli_module.compose_ct_run(
        feature_store=feast_store,
        model_registry=registry,
        published_dir=tmp_path / "published",
        repo_path=tmp_path / "feast_repo",
        data_dir=tmp_path / "feast_data",
        data_source="simulator",
        num_customers=180,
        backfill_days=90,
        seed=42,
        compute_backend="local_cpu",
        executor="local_ct_runner",
        trigger_event="manual",
        idempotency_key="ct-cli-features-1",
    )

    summary = run.run(
        CTRunRequest(
            model_name="credit_risk_batch",
            run_mode="features_only",
            trigger_event="manual",
            simulate_drift=False,
            compute_backend="local_cpu",
            git_sha="abc1234",
        )
    )

    assert summary.status == "features_only"
    assert registry.get_champion("credit_risk_batch") is None
    assert summary.bundle_path is None


def test_ct_run_cli_main_prints_summary_and_maps_status_to_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli_module,
        "compose_ct_run",
        lambda **kwargs: _fake_ct_run(_summary("promoted")),
    )
    assert cli_module.main([]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "promoted"


def test_ct_run_cli_main_failed_status_returns_exit_code_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli_module,
        "compose_ct_run",
        lambda **kwargs: _fake_ct_run(_summary("failed")),
    )
    assert cli_module.main([]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "failed"


def test_ct_run_cli_main_rollback_prints_result_and_maps_status_to_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_requests: list[CTRollbackRequest] = []

    class _FakeRollback:
        def __init__(
            self,
            *,
            model_registry: object,
            inference_scorer: object,
            published_dir: object,
        ) -> None:
            pass

        def rollback(self, request: CTRollbackRequest) -> CTRollbackResult:
            captured_requests.append(request)
            return CTRollbackResult(status="rolled_back", model_name=request.model_name)

    monkeypatch.setattr(
        cli_module, "compose_ct_run", lambda **kwargs: _fake_ct_run(_summary("promoted"))
    )
    monkeypatch.setattr(cli_module, "CTRollback", _FakeRollback)
    assert cli_module.main(["rollback", "--model", "credit_risk_batch"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "rolled_back"
    assert captured_requests[0].model_name == "credit_risk_batch"


def test_ct_run_cli_main_rollback_failed_status_returns_exit_code_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _FakeFailedRollback:
        def __init__(
            self,
            *,
            model_registry: object,
            inference_scorer: object,
            published_dir: object,
        ) -> None:
            pass

        def rollback(self, request: CTRollbackRequest) -> CTRollbackResult:
            return CTRollbackResult(
                status="failed", model_name=request.model_name, error="incompatible"
            )

    monkeypatch.setattr(
        cli_module, "compose_ct_run", lambda **kwargs: _fake_ct_run(_summary("promoted"))
    )
    monkeypatch.setattr(cli_module, "CTRollback", _FakeFailedRollback)
    assert cli_module.main(["rollback"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "failed"


def test_compose_ct_run_respects_container_env_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_dir = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"
    raw_dir = tmp_path / "raw_data"
    artifact_dir = tmp_path / "models"
    pred_dir = tmp_path / "predictions"

    monkeypatch.setenv("FEAST_REPO_PATH", str(repo_dir))
    monkeypatch.setenv("FEAST_DATA_DIR", str(data_dir))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("MODEL_ARTIFACT_DIR", str(artifact_dir))
    monkeypatch.setenv("PREDICTION_OUTPUT_DIR", str(pred_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")

    captured: dict[str, object] = {}

    class _SpyFeastStore:
        def __init__(self, repo_path: str | Path, data_dir: str | Path | None = None) -> None:
            captured["repo_path"] = Path(repo_path)
            captured["data_dir"] = Path(data_dir) if data_dir is not None else None

    class _SpyTrainingPipeline:
        def __init__(self, **kwargs: object) -> None:
            captured["artifact_dir"] = kwargs["artifact_dir"]

    class _SpyCTRun:
        def __init__(self, **kwargs: object) -> None:
            captured["published_dir"] = kwargs["published_dir"]

    monkeypatch.setattr(cli_module, "FeastFeatureStore", _SpyFeastStore)
    monkeypatch.setattr(cli_module, "TrainingPipeline", _SpyTrainingPipeline)
    monkeypatch.setattr(cli_module, "CTRun", _SpyCTRun)

    cli_module.compose_ct_run()
    assert captured["repo_path"] == repo_dir
    assert captured["data_dir"] == data_dir
    assert captured["artifact_dir"] == artifact_dir
    assert Path(str(captured["published_dir"])) == pred_dir
