"""Local CLI composition root for the pure Continuous Training orchestration use case."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from banking_fti.adapters.feast_store import FeastFeatureStore
from banking_fti.adapters.mlflow_registry import MlflowModelRegistry
from banking_fti.core.contracts import RawBankingBatch
from banking_fti.features.csv_loader import load_tutorial_csv_backfill
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.features.simulator import BankingEventSimulator, SimulatorConfig
from banking_fti.inference.batch import BatchCreditRiskConfig, CreditRiskBatchScorer
from banking_fti.orchestration.ct_run import (
    BatchSource,
    CTRun,
    CTRunRequest,
    InMemoryRunSummaryStore,
    RunMode,
    RunSummaryStore,
)
from banking_fti.ports.feature_store import FeatureStore
from banking_fti.ports.model_registry import ModelRegistry
from banking_fti.training.pipeline import TrainingPipeline

_VALID_DATA_SOURCES = ("auto", "csv", "simulator")


def _build_local_batch_source(
    *,
    feature_store: FeatureStore,
    data_source: str,
    raw_dir: str | Path | None,
    num_customers: int,
    backfill_days: int,
    seed: int,
) -> BatchSource:
    resolved_raw_dir = Path(raw_dir) if raw_dir is not None else Path("data/raw")

    def source(_request: CTRunRequest) -> RawBankingBatch:
        if data_source == "csv":
            return load_tutorial_csv_backfill(resolved_raw_dir)
        simulator = BankingEventSimulator(
            SimulatorConfig(num_customers=num_customers, backfill_days=backfill_days, seed=seed)
        )
        return simulator.generate_backfill(end_time=datetime(2026, 2, 1, 0, 0, tzinfo=UTC))

    return source


def compose_ct_run(
    *,
    model_name: str = "credit_risk_batch",
    run_mode: RunMode = "full",
    trigger_event: str = "manual",
    simulate_drift: bool = False,
    compute_backend: str = "local_cpu",
    executor: str = "local_ct_runner",
    git_sha: str | None = None,
    expected_feature_view_version: str | None = None,
    idempotency_key: str | None = None,
    feature_store: FeatureStore | None = None,
    training_pipeline: TrainingPipeline | None = None,
    batch_source: BatchSource | None = None,
    model_registry: ModelRegistry | None = None,
    inference_scorer: CreditRiskBatchScorer | None = None,
    batch_config: BatchCreditRiskConfig | None = None,
    published_dir: str | Path | None = None,
    clock: Callable[[], datetime] | None = None,
    summary_store: RunSummaryStore | None = None,
    repo_path: str | Path = "feature_repo",
    data_dir: str | Path | None = None,
    data_source: str = "auto",
    raw_dir: str | Path | None = None,
    num_customers: int = 120,
    backfill_days: int = 90,
    seed: int = 42,
) -> CTRun:
    """Wire local Feast, local MLflow and local artifact dirs into one CTRun instance."""
    resolved_store = feature_store
    if resolved_store is None:
        resolved_store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir)

    resolved_registry = model_registry
    if resolved_registry is None:
        tracking_uri = (
            os.environ.get("MLFLOW_TRACKING_URI") or ""
        ).strip() or "sqlite:///mlruns_local/registry.db"
        resolved_registry = MlflowModelRegistry(
            tracking_uri=tracking_uri,
            experiment_name=os.environ.get("MLFLOW_EXPERIMENT_NAME", "banking_fti"),
            environment=os.environ.get("MLFLOW_ENVIRONMENT", "local"),
        )

    resolved_pipeline = training_pipeline
    if resolved_pipeline is None:
        resolved_pipeline = TrainingPipeline(
            feature_store=resolved_store,
            model_registry=resolved_registry,
            model_name=model_name,
            artifact_dir=Path("artifacts/models"),
            compute_backend=compute_backend,
            executor=executor,
            cloud_metadata={
                "cloud_provider": "local",
                "trigger_event": trigger_event,
                "workflow_run_id": idempotency_key or "local-ct-run",
            },
        )

    resolved_source = data_source if data_source in _VALID_DATA_SOURCES else "auto"
    resolved_batch_source = batch_source
    if resolved_batch_source is None:
        resolved_batch_source = _build_local_batch_source(
            feature_store=resolved_store,
            data_source=resolved_source,
            raw_dir=raw_dir,
            num_customers=num_customers,
            backfill_days=backfill_days,
            seed=seed,
        )

    return CTRun(
        feature_pipeline=FeaturePipeline(feature_store=resolved_store),
        training_pipeline=resolved_pipeline,
        batch_source=resolved_batch_source,
        model_registry=resolved_registry,
        feature_store=resolved_store,
        inference_scorer=inference_scorer,
        batch_config=batch_config,
        published_dir=published_dir,
        clock=clock,
        summary_store=summary_store or InMemoryRunSummaryStore(),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="banking-fti-ct",
        description="Local Continuous Training orchestration runner (F -> T -> I-Batch -> publish)",
    )
    parser.add_argument("--model", default="credit_risk_batch")
    parser.add_argument("--mode", choices=("full", "features_only"), default="full")
    parser.add_argument("--trigger-event", default="manual")
    parser.add_argument("--simulate-drift", action="store_true")
    parser.add_argument("--compute-backend", default="local_cpu")
    parser.add_argument("--executor", default="local_ct_runner")
    parser.add_argument("--git-sha", default=None)
    parser.add_argument("--published-dir", default="artifacts/predictions/credit_risk_batch")
    parser.add_argument("--repo-path", default=os.environ.get("FEAST_REPO_PATH", "feature_repo"))
    parser.add_argument("--data-dir", default=os.environ.get("FEAST_DATA_DIR"))
    parser.add_argument("--data-source", default=os.environ.get("FEATURE_DATA_SOURCE", "auto"))
    parser.add_argument("--raw-dir", default=os.environ.get("RAW_DATA_DIR", "data/raw"))
    parser.add_argument("--num-customers", type=int, default=120)
    parser.add_argument("--backfill-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one local CT loop and print the machine-readable run summary."""
    args = _build_arg_parser().parse_args(argv)
    run = compose_ct_run(
        model_name=args.model,
        run_mode=args.mode,
        trigger_event=args.trigger_event,
        simulate_drift=args.simulate_drift,
        compute_backend=args.compute_backend,
        executor=args.executor,
        git_sha=args.git_sha,
        feature_store=None,
        published_dir=args.published_dir,
        repo_path=args.repo_path,
        data_dir=args.data_dir,
        data_source=args.data_source,
        raw_dir=args.raw_dir,
        num_customers=args.num_customers,
        backfill_days=args.backfill_days,
        seed=args.seed,
    )
    summary = run.run(
        CTRunRequest(
            model_name=args.model,
            run_mode=args.mode,
            trigger_event=args.trigger_event,
            simulate_drift=args.simulate_drift,
            compute_backend=args.compute_backend,
            git_sha=args.git_sha or "unknown",
        )
    )
    print(json.dumps(summary.to_dict(), sort_keys=True))
    if summary.status in ("promoted", "held", "features_only"):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
