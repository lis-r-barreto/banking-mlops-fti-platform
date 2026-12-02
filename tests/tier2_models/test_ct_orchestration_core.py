"""Tier 2 tests for the pure CTRun orchestration use case (F -> T -> promote/hold -> I-Batch)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from banking_fti.adapters.in_memory import InMemoryFeatureStore
from banking_fti.adapters.in_memory_model_registry import InMemoryModelRegistry
from banking_fti.core.contracts import RawBankingBatch
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.features.simulator import BankingEventSimulator, SimulatorConfig
from banking_fti.orchestration.ct_run import (
    CTRun,
    CTRunRequest,
    InMemoryRunSummaryStore,
)
from banking_fti.ports.model_registry import RegisteredModel
from banking_fti.training.gates import CreditRiskGateConfig
from banking_fti.training.pipeline import TrainingPipeline

pytest.importorskip("lightgbm")

_MODEL = "credit_risk_batch"
_STAGE_NAMES = ("features", "training", "promotion", "inference", "publish")


class FakeClock:
    """Deterministic advancing clock for orchestration timing assertions."""

    def __init__(self) -> None:
        self._now = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        current = self._now
        self._now = self._now + timedelta(milliseconds=25)
        return current


def _batch_source(request: CTRunRequest) -> RawBankingBatch:
    simulator = BankingEventSimulator(SimulatorConfig(num_customers=180, backfill_days=90, seed=42))
    return simulator.generate_backfill(end_time=datetime(2026, 2, 1, 0, 0, tzinfo=UTC))


def _seeded_model(version: int) -> RegisteredModel:
    return RegisteredModel(
        model_name=_MODEL,
        version=version,
        status="challenger",
        run_id=f"seed-{version}",
        created_at="2026-01-01T00:00:00+00:00",
        feature_view_name="credit_applications",
        feature_view_version="v1",
        feature_schema_hash="seed-hash",
        dataset_sha256="seed-sha",
        native_model_path="native.txt",
        onnx_model_path="onnx.onnx",
        preprocessor_path="preprocessor.joblib",
    )


def _build_run(
    *,
    registry: InMemoryModelRegistry | None = None,
    gate_config: CreditRiskGateConfig | None = None,
    batch_source: Callable[[CTRunRequest], RawBankingBatch] = _batch_source,
    summary_store: InMemoryRunSummaryStore | None = None,
    published_dir: Path | None = None,
) -> tuple[CTRun, InMemoryFeatureStore, InMemoryModelRegistry]:
    store = InMemoryFeatureStore()
    model_registry = registry or InMemoryModelRegistry()
    clock = FakeClock()
    feature_pipeline = FeaturePipeline(feature_store=store, clock=clock)
    training_pipeline = TrainingPipeline(
        feature_store=store,
        model_registry=model_registry,
        model_name=_MODEL,
        gate_config=gate_config or _PERMISSIVE_GATE,
    )
    run = CTRun(
        feature_pipeline=feature_pipeline,
        training_pipeline=training_pipeline,
        batch_source=batch_source,
        model_registry=model_registry,
        feature_store=store,
        published_dir=published_dir,
        clock=clock,
        summary_store=summary_store or InMemoryRunSummaryStore(),
    )
    return run, store, model_registry


_PERMISSIVE_GATE = CreditRiskGateConfig(
    min_roc_auc=0.0,
    min_default_recall=0.0,
    max_brier_score=1.1,
    max_onnx_diff=1.0,
    min_cohort_recall=0.0,
    max_cohort_recall_gap=1.1,
    min_slice_samples=1,
)

_FAILING_GATE = CreditRiskGateConfig(min_roc_auc=1.01)


def _seed_champion(registry: InMemoryModelRegistry, version: int = 1) -> None:
    challenger = registry.register_challenger(_seeded_model(version))
    registry.promote_to_champion(
        _MODEL,
        challenger.version,
        validation_passed=True,
        validation_summary="seed",
    )


def _request(**overrides: object) -> CTRunRequest:
    base: dict[str, object] = {
        "model_name": _MODEL,
        "run_mode": "full",
        "trigger_event": "manual",
        "simulate_drift": False,
        "compute_backend": "local_cpu",
        "git_sha": "abc1234",
    }
    base.update(overrides)
    return CTRunRequest(**base)  # type: ignore[arg-type]


def test_passing_gate_promotes_and_rotates_aliases(tmp_path: Path) -> None:
    run, _, registry = _build_run(published_dir=tmp_path / "published")
    _seed_champion(registry, version=1)

    summary = run.run(_request())

    assert summary.status == "promoted"
    assert summary.gate_passed is True
    assert summary.challenger_version is not None
    assert summary.champion_version == summary.challenger_version
    assert summary.previous_version == 1
    assert registry.get_champion(_MODEL) is not None
    champion = registry.get_champion(_MODEL)
    assert champion is not None
    assert champion.version == summary.champion_version
    assert registry.get_previous(_MODEL) is not None
    previous = registry.get_previous(_MODEL)
    assert previous is not None
    assert previous.version == 1
    assert registry.get_challenger(_MODEL) is None

    assert [stage.name for stage in summary.stages] == list(_STAGE_NAMES)
    assert all(stage.status == "succeeded" for stage in summary.stages)
    assert summary.bundle_path == str(tmp_path / "published")


def test_failing_gate_holds_and_leaves_champion_unchanged(tmp_path: Path) -> None:
    run, _, registry = _build_run(gate_config=_FAILING_GATE, published_dir=tmp_path / "published")
    _seed_champion(registry, version=1)

    summary = run.run(_request())

    assert summary.status == "held"
    assert summary.gate_passed is False
    assert summary.gate_reasons
    assert summary.champion_version == 1
    assert summary.previous_version is None
    promotion_stage = next(stage for stage in summary.stages if stage.name == "promotion")
    assert promotion_stage.status == "skipped"


def test_features_only_stops_after_feature_stage() -> None:
    run, store, registry = _build_run()

    summary = run.run(_request(run_mode="features_only"))

    assert summary.status == "features_only"
    assert summary.challenger_version is None
    assert summary.champion_version is None
    assert registry.get_champion(_MODEL) is None
    assert registry.get_challenger(_MODEL) is None
    assert store.read_feature_group("credit_applications") is not None
    for stage in summary.stages[1:]:
        assert stage.status == "skipped"
    assert summary.artifact_dir is None


class _FailingPromotionRegistry(InMemoryModelRegistry):
    fail_promotion: bool = False

    def promote_to_champion(
        self,
        model_name: str,
        challenger_version: int,
        *,
        validation_passed: bool,
        validation_summary: str | None = None,
    ) -> dict[str, object]:
        if not self.fail_promotion:
            return super().promote_to_champion(
                model_name,
                challenger_version,
                validation_passed=validation_passed,
                validation_summary=validation_summary,
            )
        champion = self.get_champion(model_name)
        return {
            "ok": False,
            "model_name": model_name,
            "champion_version": champion.version if champion is not None else None,
            "previous_version": None,
            "error": "registry unavailable",
        }


def test_gate_pass_with_promotion_failure_reports_failed_not_held() -> None:
    registry = _FailingPromotionRegistry()
    run, _, _ = _build_run(registry=registry)
    _seed_champion(registry, version=1)
    registry.fail_promotion = True

    summary = run.run(_request())

    assert summary.status == "failed"
    assert summary.gate_passed is True
    assert summary.error is not None
    assert "registry unavailable" in summary.error
    failed_champion = registry.get_champion(_MODEL)
    assert failed_champion is not None
    assert failed_champion.version == 1


def test_rerunning_the_same_request_is_idempotent(tmp_path: Path) -> None:
    calls = {"count": 0}

    def counting_source(request: CTRunRequest) -> RawBankingBatch:
        calls["count"] += 1
        return _batch_source(request)

    run, _, registry = _build_run(
        batch_source=counting_source, published_dir=tmp_path / "published"
    )

    first = run.run(_request(idempotency_key="retry-1"))
    second = run.run(_request(idempotency_key="retry-1"))

    assert calls["count"] == 1
    assert second.run_id == first.run_id
    assert second.reused_existing is True
    assert second.status == first.status
    champion = registry.get_champion(_MODEL)
    assert champion is not None
    assert champion.version == first.champion_version
    assert registry.get_challenger(_MODEL) is None


def test_runs_for_the_same_model_are_serialized(tmp_path: Path) -> None:
    active = {"now": 0, "max": 0}
    guard = threading.Lock()

    def tracking_source(request: CTRunRequest) -> RawBankingBatch:
        with guard:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        try:
            time.sleep(0.05)
            return _batch_source(request)
        finally:
            with guard:
                active["now"] -= 1

    run, _, _ = _build_run(batch_source=tracking_source, published_dir=tmp_path / "published")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(run.run, _request(idempotency_key=f"serial-{index}")) for index in range(2)
        ]
        results = [future.result() for future in futures]

    assert active["max"] == 1
    assert all(result.status in {"promoted", "held"} for result in results)


def test_summary_records_stage_statuses_timings_versions_and_artifacts(tmp_path: Path) -> None:
    run, _, _ = _build_run(published_dir=tmp_path / "published")

    summary = run.run(_request())

    stage_names = [stage.name for stage in summary.stages]
    assert stage_names == list(_STAGE_NAMES)
    assert all(stage.status == "succeeded" for stage in summary.stages)
    assert all(stage.duration_ms is not None and stage.duration_ms >= 0 for stage in summary.stages)
    assert summary.started_at is not None
    assert summary.ended_at is not None
    assert summary.duration_ms is not None and summary.duration_ms >= 0
    assert summary.feature_batch_id is not None
    assert summary.feature_view_version == "v1"
    assert summary.feature_schema_hash
    assert summary.artifact_dir is not None
    assert summary.bundle_path == str(tmp_path / "published")
    assert summary.compute_backend == "local_cpu"
    assert summary.git_sha == "abc1234"
    assert summary.trigger_event == "manual"

    payload = summary.to_dict()
    assert payload["status"] == summary.status
    assert isinstance(payload["stages"], list)
