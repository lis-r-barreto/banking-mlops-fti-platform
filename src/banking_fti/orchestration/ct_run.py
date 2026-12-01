"""Pure Continuous Training orchestration use case (F -> T -> promote/hold)."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal, Protocol

from banking_fti.core.contracts import RawBankingBatch
from banking_fti.features.pipeline import FeaturePipeline
from banking_fti.ports.model_registry import ModelRegistry, RegisteredModel
from banking_fti.training.pipeline import TrainingPipeline, TrainingResult

RunMode = Literal["full", "features_only"]
CTRunStatus = Literal["promoted", "held", "features_only", "failed"]
StageStatus = Literal["succeeded", "failed", "skipped", "held"]

BatchSource = Callable[["CTRunRequest"], RawBankingBatch]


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
            return self._summary(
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
        return self._summary(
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
