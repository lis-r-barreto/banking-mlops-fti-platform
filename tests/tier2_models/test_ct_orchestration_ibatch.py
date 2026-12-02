"""Tier 2 tests for CTRun I-Batch composition and atomic local bundle publication."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from banking_fti.adapters.in_memory import InMemoryFeatureStore
from banking_fti.adapters.in_memory_model_registry import InMemoryModelRegistry
from banking_fti.core.contracts import RISK_BAND_VALUES, RawBankingBatch
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.features.simulator import BankingEventSimulator, SimulatorConfig
from banking_fti.inference.batch import CreditRiskBatchScorer
from banking_fti.inference.batch.credit_risk_scorer import BatchInferenceResult
from banking_fti.orchestration.ct_run import CTRun, CTRunRequest, InMemoryRunSummaryStore
from banking_fti.ports.model_registry import RegisteredModel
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


def _batch_source(request: CTRunRequest) -> RawBankingBatch:
    simulator = BankingEventSimulator(SimulatorConfig(num_customers=180, backfill_days=90, seed=42))
    return simulator.generate_backfill(end_time=datetime(2026, 2, 1, 0, 0, tzinfo=UTC))


def _seeded_model(version: int) -> RegisteredModel:
    return RegisteredModel(
        model_name="credit_risk_batch",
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


def _seed_champion(registry: InMemoryModelRegistry, version: int = 1) -> None:
    challenger = registry.register_challenger(_seeded_model(version))
    registry.promote_to_champion(
        "credit_risk_batch",
        challenger.version,
        validation_passed=True,
        validation_summary="seed",
    )


class _FailingScorer(CreditRiskBatchScorer):
    def score(
        self,
        *,
        entity_df: object = None,
        start_time: object = None,
        end_time: object = None,
        output_dir: object = None,
    ) -> BatchInferenceResult:
        raise RuntimeError("onnx session unavailable")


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


def _make_store_and_registry() -> tuple[InMemoryFeatureStore, InMemoryModelRegistry]:
    return InMemoryFeatureStore(), InMemoryModelRegistry()


def _make_ct_run(
    *,
    store: InMemoryFeatureStore,
    registry: InMemoryModelRegistry,
    gate_config: CreditRiskGateConfig,
    published_dir: Path,
    inference_scorer: CreditRiskBatchScorer | None = None,
) -> CTRun:
    clock = _FakeClock()
    return CTRun(
        feature_pipeline=FeaturePipeline(feature_store=store, clock=clock),
        training_pipeline=TrainingPipeline(
            feature_store=store,
            model_registry=registry,
            model_name="credit_risk_batch",
            gate_config=gate_config,
        ),
        batch_source=_batch_source,
        model_registry=registry,
        feature_store=store,
        inference_scorer=inference_scorer
        or CreditRiskBatchScorer(feature_store=store, model_registry=registry, clock=clock),
        published_dir=published_dir,
        clock=clock,
        summary_store=InMemoryRunSummaryStore(),
    )


def _request() -> CTRunRequest:
    return CTRunRequest(
        model_name="credit_risk_batch",
        run_mode="full",
        trigger_event="manual",
        simulate_drift=False,
        compute_backend="local_cpu",
        git_sha="abc1234",
    )


def test_promoted_ct_run_publishes_versioned_portfolio_bundle(tmp_path: Path) -> None:
    store, registry = _make_store_and_registry()
    run = _make_ct_run(
        store=store,
        registry=registry,
        gate_config=_PERMISSIVE_GATE,
        published_dir=tmp_path / "published",
    )

    summary = run.run(_request())

    assert summary.status == "promoted"
    assert summary.error is None
    inference_stage = next(stage for stage in summary.stages if stage.name == "inference")
    assert inference_stage.status == "succeeded"
    publish_stage = next(stage for stage in summary.stages if stage.name == "publish")
    assert publish_stage.status == "succeeded"

    assert summary.bundle_path is not None
    published = Path(str(summary.bundle_path))
    assert published.is_dir()
    assert (published / "latest_predictions.parquet").is_file()
    assert (published / "portfolio_summary.json").is_file()
    assert (published / "portfolio_report.html").is_file()
    assert list(published.glob("*.tmp")) == []

    payload = json.loads((published / "portfolio_summary.json").read_text(encoding="utf-8"))
    assert payload["model_version"] == summary.champion_version
    assert payload["feature_view_version"] == "v1"
    assert payload["feature_schema_hash"]
    assert payload["rows_scored"] > 0
    assert set(payload["risk_band_counts"]) == set(RISK_BAND_VALUES)

    scored_df = pd.read_parquet(published / "latest_predictions.parquet")
    assert len(scored_df) > 0
    assert set(scored_df["risk_band"].unique()).issubset(set(RISK_BAND_VALUES))


def test_held_ct_run_with_champion_publishes_existing_champion_bundle(tmp_path: Path) -> None:
    store, registry = _make_store_and_registry()
    published = tmp_path / "published"

    promoted_run = _make_ct_run(
        store=store,
        registry=registry,
        gate_config=_PERMISSIVE_GATE,
        published_dir=published,
    )
    first = promoted_run.run(_request())
    assert first.status == "promoted"

    held_run = _make_ct_run(
        store=store, registry=registry, gate_config=_FAILING_GATE, published_dir=published
    )
    second = held_run.run(_request())

    assert second.status == "held"
    assert second.champion_version is not None
    inference_stage = next(stage for stage in second.stages if stage.name == "inference")
    assert inference_stage.status == "succeeded"
    publish_stage = next(stage for stage in second.stages if stage.name == "publish")
    assert publish_stage.status == "succeeded"
    assert second.bundle_path is not None
    assert Path(str(second.bundle_path)).is_dir()


def test_held_ct_run_without_champion_skips_inference_and_publication(tmp_path: Path) -> None:
    store, registry = _make_store_and_registry()
    run = _make_ct_run(
        store=store,
        registry=registry,
        gate_config=_FAILING_GATE,
        published_dir=tmp_path / "published",
    )

    summary = run.run(_request())

    assert summary.status == "held"
    assert summary.champion_version is None
    inference_stage = next(stage for stage in summary.stages if stage.name == "inference")
    assert inference_stage.status == "skipped"
    publish_stage = next(stage for stage in summary.stages if stage.name == "publish")
    assert publish_stage.status == "skipped"
    assert summary.bundle_path is None
    assert not (tmp_path / "published").exists()


def test_inference_failure_keeps_previous_published_bundle(tmp_path: Path) -> None:
    published = tmp_path / "published"
    store, registry = _make_store_and_registry()
    _seed_champion(registry, version=1)
    published.mkdir(parents=True, exist_ok=True)
    sentinel = published / "latest_predictions.parquet"
    sentinel.write_bytes(b"previous-bundle")
    run = _make_ct_run(
        store=store,
        registry=registry,
        gate_config=_PERMISSIVE_GATE,
        published_dir=published,
        inference_scorer=_FailingScorer(feature_store=store, model_registry=registry),
    )

    summary = run.run(_request())

    assert summary.status == "promoted"
    assert summary.error is not None
    assert "inference failed" in summary.error
    inference_stage = next(stage for stage in summary.stages if stage.name == "inference")
    assert inference_stage.status == "failed"
    publish_stage = next(stage for stage in summary.stages if stage.name == "publish")
    assert publish_stage.status == "skipped"
    assert sentinel.read_bytes() == b"previous-bundle"
