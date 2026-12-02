"""Tier 2 tests for the local synchronized rollback use case and CLI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from banking_fti.adapters.in_memory import InMemoryFeatureStore
from banking_fti.adapters.in_memory_model_registry import InMemoryModelRegistry
from banking_fti.core.contracts import RawBankingBatch
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.features.simulator import BankingEventSimulator, SimulatorConfig
from banking_fti.inference.batch import CreditRiskBatchScorer
from banking_fti.orchestration.ct_run import (
    CTRollback,
    CTRollbackRequest,
    CTRun,
    CTRunRequest,
    InMemoryRunSummaryStore,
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


def _make_run(
    *,
    store: InMemoryFeatureStore,
    registry: InMemoryModelRegistry,
    published_dir: Path,
) -> CTRun:
    clock = _FakeClock()
    return CTRun(
        feature_pipeline=FeaturePipeline(feature_store=store, clock=clock),
        training_pipeline=TrainingPipeline(
            feature_store=store,
            model_registry=registry,
            model_name="credit_risk_batch",
            gate_config=_PERMISSIVE_GATE,
        ),
        batch_source=_batch_source,
        model_registry=registry,
        feature_store=store,
        inference_scorer=CreditRiskBatchScorer(
            feature_store=store, model_registry=registry, clock=clock
        ),
        published_dir=published_dir,
        clock=clock,
        summary_store=InMemoryRunSummaryStore(),
    )


def _make_rollback(
    *,
    store: InMemoryFeatureStore,
    registry: InMemoryModelRegistry,
    published_dir: Path,
) -> CTRollback:
    return CTRollback(
        model_registry=registry,
        inference_scorer=CreditRiskBatchScorer(feature_store=store, model_registry=registry),
        published_dir=published_dir,
    )


def _request(**overrides: object) -> CTRunRequest:
    base: dict[str, object] = {
        "model_name": "credit_risk_batch",
        "run_mode": "full",
        "trigger_event": "manual",
        "simulate_drift": False,
        "compute_backend": "local_cpu",
        "git_sha": "abc1234",
    }
    base.update(overrides)
    return CTRunRequest(**base)  # type: ignore[arg-type]


def test_rollback_compatible_swaps_aliases_and_repairs_bundle(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    registry = InMemoryModelRegistry()
    run = _make_run(store=store, registry=registry, published_dir=tmp_path / "published")

    first = run.run(_request(idempotency_key="rb-first"))
    assert first.status == "promoted"
    second = run.run(_request(idempotency_key="rb-second"))
    assert second.status == "promoted"
    assert registry.get_previous("credit_risk_batch") is not None

    rollback = _make_rollback(store=store, registry=registry, published_dir=tmp_path / "published")
    result = rollback.rollback(CTRollbackRequest(model_name="credit_risk_batch"))

    assert result.status == "rolled_back"
    assert result.error is None
    assert result.champion_version is not None
    assert result.champion_version == 1
    assert result.previous_version is not None
    assert result.previous_version == 2
    assert result.feature_view_version == "v1"
    assert result.bundle_path is not None
    assert Path(str(result.bundle_path)).is_dir()
    restored_champion = registry.get_champion("credit_risk_batch")
    assert restored_champion is not None
    assert restored_champion.version == 1


def test_rollback_incompatible_fails_closed_without_alias_or_bundle_change(
    tmp_path: Path,
) -> None:
    store = InMemoryFeatureStore()
    registry = InMemoryModelRegistry()
    run = _make_run(store=store, registry=registry, published_dir=tmp_path / "published")
    first = run.run(_request(idempotency_key="rb-first"))
    assert first.status == "promoted"
    second = run.run(_request(idempotency_key="rb-second"))
    assert second.status == "promoted"
    champion_before = registry.get_champion("credit_risk_batch")
    previous_before = registry.get_previous("credit_risk_batch")
    assert champion_before is not None
    assert previous_before is not None

    published = tmp_path / "published"
    published.mkdir(parents=True, exist_ok=True)
    sentinel = published / "latest_predictions.parquet"
    sentinel.write_bytes(b"previous-bundle")

    rollback = _make_rollback(store=store, registry=registry, published_dir=published)
    result = rollback.rollback(
        CTRollbackRequest(
            model_name="credit_risk_batch",
            expected_feature_view_version="v9",
        )
    )

    assert result.status == "failed"
    assert result.error is not None
    assert "incompatible feature_view_version" in result.error
    failing_champion = registry.get_champion("credit_risk_batch")
    failing_previous = registry.get_previous("credit_risk_batch")
    assert failing_champion is not None
    assert failing_champion.version == champion_before.version
    assert failing_previous is not None
    assert failing_previous.version == previous_before.version
    assert sentinel.read_bytes() == b"previous-bundle"


def test_rollback_missing_previous_fails_closed_with_clear_reason(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    registry = InMemoryModelRegistry()
    published = tmp_path / "published"
    rollback = _make_rollback(store=store, registry=registry, published_dir=published)

    result = rollback.rollback(CTRollbackRequest(model_name="credit_risk_batch"))

    assert result.status == "failed"
    assert result.error is not None
    assert "no @previous" in result.error
    assert not published.exists()
