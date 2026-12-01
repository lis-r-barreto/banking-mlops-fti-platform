"""Tier 1 tests for Feature Pipeline (F), fail-fast gating, stats, and drift events."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from banking_fti.adapters.in_memory import InMemoryFeatureStore
from banking_fti.core.contracts import FEATURE_GROUP_CONTRACTS, RawBankingBatch
from banking_fti.core.validation import SchemaValidationError
from banking_fti.features.pipeline import (
    FeaturePipeline,
    FeaturePipelineEvent,
    _build_arg_parser,
    main,
    run_stage1_ingestion,
)
from banking_fti.features.simulator import BankingEventSimulator, SimulatorConfig


def test_feature_pipeline_backfill_persists_unencoded_features_stats_and_event() -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    fixed_clock = datetime(2026, 1, 1, 0, 5, tzinfo=UTC)
    pipeline = FeaturePipeline(
        feature_store=store,
        event_sink=emitted.append,
        clock=lambda: fixed_clock,
    )

    sim = BankingEventSimulator(SimulatorConfig(num_customers=30, backfill_days=90, seed=42))
    backfill = sim.generate_backfill(end_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC))

    result = pipeline.run_batch(backfill)

    assert result.batch_id == backfill.batch_id
    assert result.drift_detected is False
    assert len(result.events) == 1
    assert result.events[0].event_type == "new_features_ready"
    assert result.events[0].emitted_at == fixed_clock
    assert len(emitted) == 1
    # Ensure structured event serializes cleanly to JSON
    serialized = json.dumps(emitted[0].to_dict())
    assert "new_features_ready" in serialized

    for group_name, contract in FEATURE_GROUP_CONTRACTS.items():
        expected_hash = contract.schema_hash()
        assert store.get_schema_hash(group_name) == expected_hash
        assert result.receipts[group_name].schema_hash == expected_hash
        assert result.group_stats[group_name].schema_hash == expected_hash
        stored = store.read_feature_group(group_name)
        assert not stored.empty
        assert tuple(stored.columns) == contract.all_columns()

    stored_profiles = store.read_feature_group("customer_profiles")
    assert set(stored_profiles["home_ownership"]).issubset({"RENT", "MORTGAGE", "OWN", "OTHER"})


def test_feature_pipeline_fails_fast_without_writing_any_rows_on_invalid_batch() -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    pipeline = FeaturePipeline(feature_store=store, event_sink=emitted.append)

    sim = BankingEventSimulator(SimulatorConfig(num_customers=15, backfill_days=10, seed=7))
    batch = sim.generate_backfill(end_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC))

    corrupt_apps = batch.credit_applications.copy()
    corrupt_apps.loc[0, "dti_ratio"] = -0.50
    corrupt_batch = RawBankingBatch(
        customer_profiles=batch.customer_profiles,
        card_events=batch.card_events,
        credit_applications=corrupt_apps,
        batch_id="bad-batch",
    )

    with pytest.raises(SchemaValidationError) as exc_info:
        pipeline.run_batch(corrupt_batch)

    assert exc_info.value.dataset_name == "credit_applications"
    assert len(emitted) == 0
    for group_name in FEATURE_GROUP_CONTRACTS:
        assert store.get_schema_hash(group_name) is None
        assert store.read_feature_group(group_name).empty


def test_feature_pipeline_emits_drift_event_on_simulate_drift_and_stays_quiet_on_nominal() -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    pipeline = FeaturePipeline(feature_store=store, event_sink=emitted.append)

    sim = BankingEventSimulator(
        SimulatorConfig(
            num_customers=60,
            backfill_days=30,
            avg_applications_per_day=30.0,
            seed=42,
        )
    )
    t0 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    backfill = sim.generate_backfill(end_time=t0)
    ref_result = pipeline.run_batch(backfill)

    nominal_inc = sim.generate_incremental_batch(
        start_time=t0, window_hours=24, simulate_drift=False, batch_seq=1
    )
    nominal_result = pipeline.run_batch(
        nominal_inc,
        history_card_events=backfill.card_events,
        reference_stats=ref_result.group_stats,
    )
    assert nominal_result.drift_detected is False
    assert [e.event_type for e in nominal_result.events] == ["new_features_ready"]

    drifted_inc = sim.generate_incremental_batch(
        start_time=t0, window_hours=24, simulate_drift=True, batch_seq=2
    )
    drifted_result = pipeline.run_batch(
        drifted_inc,
        history_card_events=backfill.card_events,
        reference_stats=ref_result.group_stats,
    )
    assert drifted_result.drift_detected is True
    assert [e.event_type for e in drifted_result.events] == [
        "new_features_ready",
        "drift_detected",
    ]
    drift_event = drifted_result.events[1]
    assert "credit_applications.dti_ratio" in drift_event.drifted_features
    assert len(emitted) == 4


def test_feature_pipeline_cli_data_source_defaults_to_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FEATURE_DATA_SOURCE", raising=False)
    assert _build_arg_parser().parse_args([]).data_source == "auto"

    monkeypatch.setenv("FEATURE_DATA_SOURCE", "simulator")
    assert _build_arg_parser().parse_args([]).data_source == "simulator"
    assert _build_arg_parser().parse_args(["--data-source", "csv"]).data_source == "csv"

    monkeypatch.setenv("FEATURE_DATA_SOURCE", "csv")
    assert _build_arg_parser().parse_args([]).data_source == "csv"
    assert _build_arg_parser().parse_args(["--data-source", "simulator"]).data_source == "simulator"

    recorded: dict[str, object] = {}

    def _fake_ingestion(**kwargs: object) -> object:
        recorded.update(kwargs)

        class _DummySummary:
            def to_dict(self) -> dict[str, object]:
                return {"data_source": kwargs["data_source"]}

        return _DummySummary()

    monkeypatch.setenv("FEATURE_DATA_SOURCE", "simulator")
    monkeypatch.setattr("banking_fti.features.pipeline.run_stage1_ingestion", _fake_ingestion)
    exit_code = main(["--repo-path", "feature_repo"])
    assert exit_code == 0
    assert recorded["data_source"] == "simulator"


def test_stage1_simulator_ingestion_to_training_promotes_and_detects_drift(
    tmp_path: Path,
) -> None:
    pytest.importorskip("lightgbm")
    from banking_fti.training.pipeline import run_stage1_training

    repo_path = Path(__file__).resolve().parents[2] / "feature_repo"

    nominal_data_dir = tmp_path / "feast_nominal"
    nominal_ingestion = run_stage1_ingestion(
        repo_path=repo_path,
        data_dir=nominal_data_dir,
        data_source="simulator",
        simulate_drift=False,
    )
    assert nominal_ingestion.data_source == "simulator"
    assert nominal_ingestion.drift_detected is False

    training_result = run_stage1_training(
        repo_path=repo_path,
        data_dir=nominal_data_dir,
        artifact_dir=tmp_path / "artifacts",
    )
    assert training_result.gate_passed is True
    assert training_result.promoted is True
    assert training_result.parity_pass is True
    assert training_result.onnx_max_abs_diff is not None
    assert training_result.onnx_max_abs_diff < 1e-5
    assert training_result.fairness_passed is True

    drift_data_dir = tmp_path / "feast_drift"
    drift_ingestion = run_stage1_ingestion(
        repo_path=repo_path,
        data_dir=drift_data_dir,
        data_source="simulator",
        simulate_drift=True,
    )
    assert drift_ingestion.data_source == "simulator"
    assert drift_ingestion.drift_detected is True


def test_feature_pipeline_cli_empty_env_var_falls_back_to_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FEATURE_DATA_SOURCE", "")
    assert _build_arg_parser().parse_args([]).data_source == "auto"

    recorded: dict[str, object] = {}

    def _fake_ingestion(**kwargs: object) -> object:
        recorded.update(kwargs)

        class _DummySummary:
            def to_dict(self) -> dict[str, object]:
                return {"data_source": kwargs["data_source"]}

        return _DummySummary()

    monkeypatch.setattr("banking_fti.features.pipeline.run_stage1_ingestion", _fake_ingestion)
    exit_code = main(["--repo-path", "feature_repo"])
    assert exit_code == 0
    assert recorded["data_source"] == "auto"


@pytest.mark.parametrize("bad_source", ["invalid_source", "SIMULATOR", " simulator "])
def test_feature_pipeline_cli_invalid_env_var_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
    bad_source: str,
) -> None:
    monkeypatch.setenv("FEATURE_DATA_SOURCE", bad_source)

    with pytest.raises(SystemExit) as parse_exc:
        _build_arg_parser().parse_args([])
    assert parse_exc.value.code == 2

    def _fail_if_called(**kwargs: object) -> object:
        raise AssertionError(f"run_stage1_ingestion should not be called: {kwargs}")

    monkeypatch.setattr("banking_fti.features.pipeline.run_stage1_ingestion", _fail_if_called)
    with pytest.raises(SystemExit) as main_exc:
        main(["--repo-path", "feature_repo"])
    assert main_exc.value.code == 2


def test_feature_pipeline_cli_explicit_data_source_overrides_invalid_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FEATURE_DATA_SOURCE", "bogus")
    assert _build_arg_parser().parse_args(["--data-source", "simulator"]).data_source == "simulator"

    recorded: dict[str, object] = {}

    def _fake_ingestion(**kwargs: object) -> object:
        recorded.update(kwargs)

        class _DummySummary:
            def to_dict(self) -> dict[str, object]:
                return {"data_source": kwargs["data_source"]}

        return _DummySummary()

    monkeypatch.setattr("banking_fti.features.pipeline.run_stage1_ingestion", _fake_ingestion)
    exit_code = main(["--repo-path", "feature_repo", "--data-source", "simulator"])
    assert exit_code == 0
    assert recorded["data_source"] == "simulator"


def test_run_stage1_ingestion_rejects_invalid_data_source_before_io(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("Should fail fast before touching Feast or simulator")

    monkeypatch.setattr("banking_fti.adapters.feast_store.FeastFeatureStore", _fail_if_called)
    monkeypatch.setattr("banking_fti.features.simulator.BankingEventSimulator", _fail_if_called)

    invalid_source: Any = "invalid"
    with pytest.raises(ValueError, match="data_source"):
        run_stage1_ingestion(
            repo_path=tmp_path / "feature_repo",
            data_dir=tmp_path / "feast_data",
            data_source=invalid_source,
        )


def test_run_stage1_ingestion_uses_injected_feature_store(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    repo_path = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"

    summary = run_stage1_ingestion(
        repo_path=repo_path,
        data_dir=data_dir,
        data_source="simulator",
        num_customers=20,
        backfill_days=10,
        incremental_batches=1,
        feature_store=store,
    )

    assert summary.data_source == "simulator"
    assert summary.batches_run == 2
    assert summary.repo_path == str(repo_path)
    assert summary.data_dir == str(data_dir)
    for group_name, contract in FEATURE_GROUP_CONTRACTS.items():
        assert summary.rows_written[group_name] > 0
        assert store.get_schema_hash(group_name) == contract.schema_hash()
        assert not store.read_feature_group(group_name).empty


def test_run_stage1_ingestion_uses_injected_feature_pipeline(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    pipeline = FeaturePipeline(feature_store=store, event_sink=emitted.append)

    summary = run_stage1_ingestion(
        repo_path=tmp_path / "feature_repo",
        data_dir=tmp_path / "feast_data",
        data_source="simulator",
        num_customers=20,
        backfill_days=10,
        incremental_batches=0,
        feature_pipeline=pipeline,
    )

    assert summary.batches_run == 1
    assert [event.event_type for event in emitted] == ["new_features_ready"]
    assert not store.read_feature_group("credit_applications").empty


def test_run_stage1_ingestion_rejects_both_injected_adapters(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    pipeline = FeaturePipeline(feature_store=store)

    with pytest.raises(ValueError, match="either feature_store or feature_pipeline"):
        run_stage1_ingestion(
            repo_path=tmp_path / "feature_repo",
            data_dir=tmp_path / "feast_data",
            data_source="simulator",
            feature_store=store,
            feature_pipeline=pipeline,
        )
