"""Pure Continuous Training orchestration use case (F -> T -> promote/hold -> I-Batch)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from banking_fti.core.contracts import RawBankingBatch
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.inference.batch import BatchInferenceResult, CreditRiskBatchScorer
from banking_fti.inference.batch.credit_risk_scorer import BatchCreditRiskConfig
from banking_fti.ports.feature_store import FeatureStore
from banking_fti.ports.model_registry import (
    ModelRegistry,
    RegisteredModel,
    validate_rollback_compatibility,
)
from banking_fti.training.pipeline import TrainingPipeline, TrainingResult

RunMode = Literal["full", "features_only"]
CTRunStatus = Literal["promoted", "held", "features_only", "failed"]
StageStatus = Literal["succeeded", "failed", "skipped", "held"]

BatchSource = Callable[["CTRunRequest"], RawBankingBatch]
_DEFAULT_PUBLISHED_DIR = Path("artifacts/predictions/credit_risk_batch")


@dataclass(frozen=True)
class CTRunRequest:
    """Typed, decision-rich input for a single Continuous Training run."""

    model_name: str
    run_mode: RunMode = "full"
    trigger_event: str = "manual"
    simulate_drift: bool = False
    compute_backend: str = "local_cpu"
    git_sha: str = "unknown"
    expected_feature_view_version: str | None = None
    idempotency_key: str | None = None

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")
        if self.run_mode not in ("full", "features_only"):
            raise ValueError(f"invalid run_mode {self.run_mode!r}")

    def to_dict(self) -> dict[str, object]:
        """Serialize the request into a JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "run_mode": self.run_mode,
            "trigger_event": self.trigger_event,
            "simulate_drift": self.simulate_drift,
            "compute_backend": self.compute_backend,
            "git_sha": self.git_sha,
            "expected_feature_view_version": self.expected_feature_view_version,
            "idempotency_key": self.idempotency_key,
        }


@dataclass(frozen=True)
class StageRecord:
    """Status and timing for a single orchestration stage."""

    name: str
    status: StageStatus
    started_at: str
    ended_at: str
    duration_ms: int
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize the stage record into a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CTRunSummary:
    """Machine-readable outcome of one Continuous Training run."""

    run_id: str
    idempotency_key: str
    model_name: str
    run_mode: RunMode
    trigger_event: str
    simulate_drift: bool
    compute_backend: str
    git_sha: str
    status: CTRunStatus
    started_at: str
    ended_at: str
    duration_ms: int
    stages: tuple[StageRecord, ...]
    gate_passed: bool | None = None
    gate_reasons: tuple[str, ...] = ()
    challenger_version: int | None = None
    champion_version: int | None = None
    previous_version: int | None = None
    feature_view_version: str | None = None
    feature_schema_hash: str | None = None
    feature_batch_id: str | None = None
    artifact_dir: str | None = None
    bundle_path: str | None = None
    error: str | None = None
    reused_existing: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize the run summary into a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "idempotency_key": self.idempotency_key,
            "model_name": self.model_name,
            "run_mode": self.run_mode,
            "trigger_event": self.trigger_event,
            "simulate_drift": self.simulate_drift,
            "compute_backend": self.compute_backend,
            "git_sha": self.git_sha,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "stages": [stage.to_dict() for stage in self.stages],
            "gate_passed": self.gate_passed,
            "gate_reasons": list(self.gate_reasons),
            "challenger_version": self.challenger_version,
            "champion_version": self.champion_version,
            "previous_version": self.previous_version,
            "feature_view_version": self.feature_view_version,
            "feature_schema_hash": self.feature_schema_hash,
            "feature_batch_id": self.feature_batch_id,
            "artifact_dir": self.artifact_dir,
            "bundle_path": self.bundle_path,
            "error": self.error,
            "reused_existing": self.reused_existing,
        }


class RunSummaryStore(Protocol):
    """Idempotency store for completed run summaries."""

    def get(self, key: str) -> CTRunSummary | None:
        """Return the stored summary for `key`, if any."""
        ...

    def put(self, key: str, summary: CTRunSummary) -> None:
        """Persist `summary` under `key`."""
        ...


class InMemoryRunSummaryStore:
    """Thread-safe, process-local RunSummaryStore implementation."""

    def __init__(self) -> None:
        self._entries: dict[str, CTRunSummary] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> CTRunSummary | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: str, summary: CTRunSummary) -> None:
        with self._lock:
            self._entries[key] = summary


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _duration_ms(started_at: datetime, ended_at: datetime) -> int:
    return max(0, int((ended_at - started_at).total_seconds() * 1000))


def _stage(
    name: str,
    status: StageStatus,
    started_at: datetime,
    ended_at: datetime,
    *,
    detail: str | None = None,
) -> StageRecord:
    return StageRecord(
        name=name,
        status=status,
        started_at=started_at.isoformat(),
        ended_at=ended_at.isoformat(),
        duration_ms=_duration_ms(started_at, ended_at),
        detail=detail,
    )


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _gate_summary(result: TrainingResult) -> str:
    return (
        f"AUC={result.holdout_auc:.3f}, Recall={result.holdout_recall:.3f}, "
        f"Brier={result.brier_score:.3f}, parity={result.parity_pass}"
    )


def _score_and_publish(
    scorer: CreditRiskBatchScorer,
    *,
    published_dir: str | Path,
    clock: Callable[[], datetime],
) -> tuple[BatchInferenceResult | None, Path, str | None]:
    """Score the current champion into a staging bundle and atomically publish it."""
    clock()
    published_path = Path(published_dir)
    error: str | None = None
    inference_result: BatchInferenceResult | None = None
    try:
        published_path.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix="ct_publish_", dir=str(published_path.parent)))
        try:
            inference_result = scorer.score(output_dir=staging_dir)
            _swap_bundle(staging_dir, published_path)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
    except Exception as exc:
        error = f"inference failed: {exc}"
        return (None, published_path, error)
    assert inference_result is not None
    return (inference_result, published_path, None)


def _swap_bundle(staging_dir: Path, published_dir: Path) -> None:
    published_dir.mkdir(parents=True, exist_ok=True)
    for artifact in sorted(staging_dir.iterdir()):
        if artifact.is_file():
            target = published_dir / artifact.name
            os.replace(artifact, target)
            os.chmod(target, 0o644)


class CTRun:
    """Compose the real Feature and Training stages into one gated CT run.

    The use case is plain Python: it never touches Airflow. Runs for the same model
    are serialized in-process, and completed non-failed runs are idempotent per key.
    """

    def __init__(
        self,
        *,
        feature_pipeline: FeaturePipeline,
        training_pipeline: TrainingPipeline,
        batch_source: BatchSource,
        model_registry: ModelRegistry | None = None,
        feature_store: FeatureStore | None = None,
        inference_scorer: CreditRiskBatchScorer | None = None,
        batch_config: BatchCreditRiskConfig | None = None,
        published_dir: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
        summary_store: RunSummaryStore | None = None,
    ) -> None:
        self._feature_pipeline = feature_pipeline
        self._training_pipeline = training_pipeline
        self._model_registry = model_registry or training_pipeline.model_registry
        self._batch_source = batch_source
        self._clock = clock or _utc_now
        self._summary_store = summary_store or InMemoryRunSummaryStore()
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._published_dir = (
            Path(published_dir) if published_dir is not None else _DEFAULT_PUBLISHED_DIR
        )
        scorer = inference_scorer
        if scorer is None:
            if feature_store is None:
                raise ValueError("feature_store is required when inference_scorer is not provided")
            scorer = CreditRiskBatchScorer(
                feature_store=feature_store,
                model_registry=self._model_registry,
                config=batch_config,
                clock=self._clock,
            )
        self._scorer = scorer

    def run(self, request: CTRunRequest) -> CTRunSummary:
        """Execute one CT run, honoring per-model serialization and idempotency."""
        key = self._idempotency_key(request)
        with self._lock_for(request.model_name):
            cached = self._summary_store.get(key)
            if cached is not None:
                return replace(cached, reused_existing=True)
            summary = self._execute(request, key)
            if summary.status != "failed":
                self._summary_store.put(key, summary)
            return summary

    @property
    def scorer(self) -> CreditRiskBatchScorer:
        return self._scorer

    @property
    def model_registry(self) -> ModelRegistry:
        return self._model_registry

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _lock_for(self, model_name: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(model_name)
            if lock is None:
                lock = threading.Lock()
                self._locks[model_name] = lock
            return lock

    def _idempotency_key(self, request: CTRunRequest) -> str:
        if request.idempotency_key:
            return request.idempotency_key
        signature = request.to_dict()
        signature.pop("idempotency_key", None)
        payload = json.dumps(signature, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _execute(self, request: CTRunRequest, key: str) -> CTRunSummary:
        started = self._clock()
        stages: list[StageRecord] = []

        feature_start = self._clock()
        try:
            batch = self._batch_source(request)
            feature_result = self._feature_pipeline.run_batch(batch)
        except Exception as exc:
            feature_end = self._clock()
            stages.append(_stage("features", "failed", feature_start, feature_end, detail=str(exc)))
            return self._summary(
                request,
                key,
                "failed",
                started,
                feature_end,
                stages,
                error=f"feature stage failed: {exc}",
            )
        feature_end = self._clock()
        stages.append(
            _stage(
                "features", "succeeded", feature_start, feature_end, detail=feature_result.batch_id
            )
        )

        if request.run_mode == "features_only":
            skipped_at = self._clock()
            stages.append(
                _stage("training", "skipped", skipped_at, skipped_at, detail="features_only")
            )
            stages.append(
                _stage("promotion", "skipped", skipped_at, skipped_at, detail="features_only")
            )
            stages.append(
                _stage("inference", "skipped", skipped_at, skipped_at, detail="features_only")
            )
            stages.append(
                _stage("publish", "skipped", skipped_at, skipped_at, detail="features_only")
            )
            return self._summary(
                request,
                key,
                "features_only",
                started,
                skipped_at,
                stages,
                feature_batch_id=feature_result.batch_id,
            )

        training_start = self._clock()
        try:
            training_result = self._training_pipeline.train(auto_promote=False)
        except Exception as exc:
            training_end = self._clock()
            stages.append(
                _stage("training", "failed", training_start, training_end, detail=str(exc))
            )
            return self._summary(
                request,
                key,
                "failed",
                started,
                training_end,
                stages,
                error=f"training stage failed: {exc}",
                feature_batch_id=feature_result.batch_id,
            )
        training_end = self._clock()

        if not training_result.gate_passed:
            stages.append(
                _stage(
                    "training",
                    "held",
                    training_start,
                    training_end,
                    detail="validation gate failed",
                )
            )
            skipped_at = self._clock()
            stages.append(
                _stage("promotion", "skipped", skipped_at, skipped_at, detail="gate held")
            )
            final_summary = self._summary(
                request,
                key,
                "held",
                started,
                skipped_at,
                stages,
                gate_passed=False,
                gate_reasons=training_result.gate_reasons,
                challenger_version=training_result.challenger_version,
                champion_version=training_result.champion_version,
                previous_version=training_result.previous_version,
                feature_batch_id=feature_result.batch_id,
                artifact_dir=training_result.artifact_dir,
            )
            return self._run_inference_and_publish(
                request=request,
                summary=final_summary,
                stages=stages,
            )

        stages.append(
            _stage(
                "training", "succeeded", training_start, training_end, detail="validation passed"
            )
        )

        promotion_start = self._clock()
        if training_result.challenger_version is None:
            promotion_end = self._clock()
            stages.append(
                _stage(
                    "promotion",
                    "failed",
                    promotion_start,
                    promotion_end,
                    detail="no challenger registered",
                )
            )
            return self._summary(
                request,
                key,
                "failed",
                started,
                promotion_end,
                stages,
                gate_passed=True,
                gate_reasons=training_result.gate_reasons,
                challenger_version=None,
                champion_version=training_result.champion_version,
                previous_version=training_result.previous_version,
                feature_batch_id=feature_result.batch_id,
                artifact_dir=training_result.artifact_dir,
                error="promotion failed: no challenger registered",
            )

        try:
            promotion = self._model_registry.promote_to_champion(
                model_name=request.model_name,
                challenger_version=training_result.challenger_version,
                validation_passed=True,
                validation_summary=_gate_summary(training_result),
            )
        except Exception as exc:
            promotion_end = self._clock()
            stages.append(
                _stage("promotion", "failed", promotion_start, promotion_end, detail=str(exc))
            )
            return self._summary(
                request,
                key,
                "failed",
                started,
                promotion_end,
                stages,
                gate_passed=True,
                gate_reasons=training_result.gate_reasons,
                challenger_version=training_result.challenger_version,
                champion_version=training_result.champion_version,
                previous_version=training_result.previous_version,
                feature_batch_id=feature_result.batch_id,
                artifact_dir=training_result.artifact_dir,
                error=f"promotion failed: {exc}",
            )

        promotion_end = self._clock()
        if not bool(promotion.get("ok")):
            error = str(promotion.get("error") or "unknown promotion error")
            stages.append(
                _stage("promotion", "failed", promotion_start, promotion_end, detail=error)
            )
            return self._summary(
                request,
                key,
                "failed",
                started,
                promotion_end,
                stages,
                gate_passed=True,
                gate_reasons=training_result.gate_reasons,
                challenger_version=training_result.challenger_version,
                champion_version=training_result.champion_version,
                previous_version=training_result.previous_version,
                feature_batch_id=feature_result.batch_id,
                artifact_dir=training_result.artifact_dir,
                error=f"promotion failed: {error}",
            )

        stages.append(
            _stage("promotion", "succeeded", promotion_start, promotion_end, detail="promoted")
        )
        final_summary = self._summary(
            request,
            key,
            "promoted",
            started,
            promotion_end,
            stages,
            gate_passed=True,
            gate_reasons=training_result.gate_reasons,
            challenger_version=training_result.challenger_version,
            champion_version=_as_int(promotion.get("champion_version")),
            previous_version=_as_int(promotion.get("previous_version")),
            feature_batch_id=feature_result.batch_id,
            artifact_dir=training_result.artifact_dir,
        )
        return self._run_inference_and_publish(
            request=request,
            summary=final_summary,
            stages=stages,
        )

    def _run_inference_and_publish(
        self,
        *,
        request: CTRunRequest,
        summary: CTRunSummary,
        stages: list[StageRecord],
    ) -> CTRunSummary:
        """Score the promoted champion and atomically publish the portfolio bundle."""
        champion = self._model_registry.get_champion(request.model_name)
        if champion is None:
            skip_at = self._clock()
            stages.append(_stage("inference", "skipped", skip_at, skip_at, detail="no @champion"))
            stages.append(_stage("publish", "skipped", skip_at, skip_at, detail="no @champion"))
            return replace(summary, stages=tuple(stages), error=None, bundle_path=None)

        inference_start = self._clock()
        inference_result, _bundle_path, inference_error = _score_and_publish(
            self._scorer,
            published_dir=self._published_dir,
            clock=self._clock,
        )
        inference_end = self._clock()
        if inference_error is not None or inference_result is None:
            stages.append(
                _stage(
                    "inference",
                    "failed",
                    inference_start,
                    inference_end,
                    detail=inference_error,
                )
            )
            stages.append(
                _stage(
                    "publish",
                    "skipped",
                    inference_end,
                    inference_end,
                    detail="bundle not published",
                )
            )
            return replace(
                summary,
                stages=tuple(stages),
                error=f"inference failed: {inference_error}",
                bundle_path=None,
            )
        stages.append(
            _stage(
                "inference",
                "succeeded",
                inference_start,
                inference_end,
                detail=f"rows_scored={inference_result.rows_scored}",
            )
        )

        stages.append(
            _stage(
                "publish",
                "succeeded",
                inference_end,
                inference_end,
                detail=f"bundle={self._published_dir}",
            )
        )
        final_summary = replace(
            summary, stages=tuple(stages), error=None, bundle_path=str(self._published_dir)
        )
        return final_summary

    def _summary(
        self,
        request: CTRunRequest,
        key: str,
        status: CTRunStatus,
        started: datetime,
        ended: datetime,
        stages: list[StageRecord],
        *,
        gate_passed: bool | None = None,
        gate_reasons: tuple[str, ...] = (),
        challenger_version: int | None = None,
        champion_version: int | None = None,
        previous_version: int | None = None,
        feature_batch_id: str | None = None,
        artifact_dir: str | None = None,
        error: str | None = None,
    ) -> CTRunSummary:
        feature_view_version, feature_schema_hash = self._alias_metadata(request.model_name)
        return CTRunSummary(
            run_id=key,
            idempotency_key=key,
            model_name=request.model_name,
            run_mode=request.run_mode,
            trigger_event=request.trigger_event,
            simulate_drift=request.simulate_drift,
            compute_backend=request.compute_backend,
            git_sha=request.git_sha,
            status=status,
            started_at=started.isoformat(),
            ended_at=ended.isoformat(),
            duration_ms=_duration_ms(started, ended),
            stages=tuple(stages),
            gate_passed=gate_passed,
            gate_reasons=gate_reasons,
            challenger_version=challenger_version,
            champion_version=champion_version,
            previous_version=previous_version,
            feature_view_version=feature_view_version,
            feature_schema_hash=feature_schema_hash,
            feature_batch_id=feature_batch_id,
            artifact_dir=artifact_dir,
            error=error,
        )

    def _alias_metadata(self, model_name: str) -> tuple[str | None, str | None]:
        candidates: tuple[RegisteredModel | None, ...] = (
            self._model_registry.get_champion(model_name),
            self._model_registry.get_challenger(model_name),
            self._model_registry.get_previous(model_name),
        )
        for model in candidates:
            if model is not None:
                return model.feature_view_version, model.feature_schema_hash
        return None, None


@dataclass(frozen=True)
class CTRollbackRequest:
    """Typed request for one local synchronized rollback run."""

    model_name: str
    expected_feature_view_version: str | None = None
    idempotency_key: str | None = None


@dataclass(frozen=True)
class CTRollbackResult:
    """Outcome of the local synchronized rollback use case."""

    status: Literal["rolled_back", "failed"]
    model_name: str
    champion_version: int | None = None
    previous_version: int | None = None
    feature_view_version: str | None = None
    error: str | None = None
    elapsed_ms: int = 0
    bundle_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize the rollback result into a JSON-compatible dictionary."""
        return {
            "status": self.status,
            "model_name": self.model_name,
            "champion_version": self.champion_version,
            "previous_version": self.previous_version,
            "feature_view_version": self.feature_view_version,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "bundle_path": self.bundle_path,
        }


class CTRollback:
    """Synchronized local rollback: verify compatibility, swap aliases, republish bundle."""

    def __init__(
        self,
        *,
        model_registry: ModelRegistry,
        inference_scorer: CreditRiskBatchScorer,
        published_dir: str | Path,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._model_registry = model_registry
        self._scorer = inference_scorer
        self._published_dir = Path(published_dir)
        self._clock = clock or _utc_now

    def rollback(self, request: CTRollbackRequest) -> CTRollbackResult:
        """Roll back the champion to the previous version and republish the bundle."""
        started = self._clock()
        ended = self._clock()

        champion = self._model_registry.get_champion(request.model_name)
        previous = self._model_registry.get_previous(request.model_name)
        failure = validate_rollback_compatibility(
            model_name=request.model_name,
            current_champion=champion,
            previous=previous,
            expected_feature_view_version=request.expected_feature_view_version,
        )
        if failure is not None:
            return self._finalize(
                request,
                status="failed",
                started=started,
                ended=ended,
                error=str(failure.get("error") or "rollback failed"),
                champion_version=champion.version if champion is not None else None,
                previous_version=previous.version if previous is not None else None,
            )

        rollback_outcome = self._model_registry.rollback_to_previous(
            model_name=request.model_name,
            expected_feature_view_version=request.expected_feature_view_version,
        )
        if not bool(rollback_outcome.get("ok")):
            return self._finalize(
                request,
                status="failed",
                started=started,
                ended=ended,
                error=str(rollback_outcome.get("error") or "rollback failed"),
                champion_version=champion.version if champion is not None else None,
                previous_version=previous.version if previous is not None else None,
            )

        inference_result, bundle_path, inference_error = _score_and_publish(
            self._scorer,
            published_dir=self._published_dir,
            clock=self._clock,
        )
        ended = self._clock()
        if inference_error is not None or inference_result is None:
            return self._finalize(
                request,
                status="failed",
                started=started,
                ended=ended,
                error=f"inference failed: {inference_error}",
                champion_version=None,
                previous_version=None,
            )

        restored_champion = self._model_registry.get_champion(request.model_name)
        restored_previous = self._model_registry.get_previous(request.model_name)
        return self._finalize(
            request,
            status="rolled_back",
            started=started,
            ended=ended,
            champion_version=restored_champion.version if restored_champion is not None else None,
            previous_version=restored_previous.version if restored_previous is not None else None,
            feature_view_version=restored_champion.feature_view_version
            if restored_champion is not None
            else None,
            bundle_path=str(bundle_path),
        )

    def _finalize(
        self,
        request: CTRollbackRequest,
        *,
        status: Literal["rolled_back", "failed"],
        started: datetime,
        ended: datetime,
        error: str | None = None,
        champion_version: int | None = None,
        previous_version: int | None = None,
        feature_view_version: str | None = None,
        bundle_path: str | None = None,
    ) -> CTRollbackResult:
        return CTRollbackResult(
            status=status,
            model_name=request.model_name,
            champion_version=champion_version,
            previous_version=previous_version,
            feature_view_version=feature_view_version,
            error=error,
            elapsed_ms=_duration_ms(started, ended),
            bundle_path=bundle_path,
        )
