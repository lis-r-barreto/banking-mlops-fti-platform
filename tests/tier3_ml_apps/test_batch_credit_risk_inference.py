"""Tier 3 tests for ONNX-only Batch Credit Risk Inference (I-Batch) and configs/credit_risk.yaml."""

from __future__ import annotations

import inspect
import json
import shutil
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import yaml

from banking_fti.adapters.feast_store import FeastFeatureStore
from banking_fti.adapters.in_memory import InMemoryFeatureStore
from banking_fti.adapters.in_memory_model_registry import InMemoryModelRegistry
from banking_fti.adapters.mlflow_registry import MlflowModelRegistry
from banking_fti.core.contracts import (
    BATCH_CREDIT_RISK_OUTPUT_COLUMNS,
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
    EVENT_TIMESTAMP_COL,
    RISK_BAND_VALUES,
    compute_combined_schema_hash,
)
from banking_fti.core.preprocessor import TabularPreprocessor
from banking_fti.core.validation import SchemaValidationError, validate_batch_credit_risk_outputs
from banking_fti.inference.batch import credit_risk_scorer as scorer_mod
from banking_fti.inference.batch.credit_risk_scorer import (
    BatchCreditRiskConfig,
    CreditRiskBatchScorer,
    assign_risk_band,
    load_credit_risk_config,
)
from banking_fti.ports.feature_store import FeatureStore, SchemaMismatchError
from banking_fti.ports.model_registry import RegisteredModel
from banking_fti.training.gates import CreditRiskGateConfig
from banking_fti.training.pipeline import TrainingPipeline

pytest.importorskip("lightgbm")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def _populate_separable_credit_store(
    store: FeatureStore,
    *,
    num_customers: int = 160,
    num_apps: int = 400,
    seed: int = 17,
    application_id_prefix: str = "APP-",
    customer_id_prefix: str = "CUST-",
) -> pd.DataFrame:
    """Populate a FeatureStore with deterministic separable credit applications across cohorts."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    tiers = np.array([35_000.0, 75_000.0, 130_000.0])
    incomes = np.array([tiers[i % 3] + rng.uniform(-5000.0, 5000.0) for i in range(num_customers)])
    home_choices = np.array(["RENT", "MORTGAGE", "OWN", "OTHER"])
    homes = np.array([home_choices[i % 4] for i in range(num_customers)])
    cust_ids = [f"{customer_id_prefix}{i:04d}" for i in range(num_customers)]

    profiles = pd.DataFrame(
        {
            "customer_id": cust_ids,
            "event_timestamp": [base_time] * num_customers,
            "age_years": rng.integers(23, 68, size=num_customers),
            "income_annual": incomes,
            "employment_years": rng.uniform(1.0, 25.0, size=num_customers),
            "home_ownership": homes,
            "tenure_months": rng.integers(6, 120, size=num_customers),
            "num_active_cards": rng.integers(1, 4, size=num_customers),
        }
    )

    aggs = pd.DataFrame(
        {
            "cc_num": [f"40000000{i:08d}" for i in range(num_customers)],
            "customer_id": cust_ids,
            "event_timestamp": [base_time] * num_customers,
            "tx_amount_mavg_7d": rng.uniform(40.0, 350.0, size=num_customers),
            "tx_amount_mstd_7d": rng.uniform(5.0, 90.0, size=num_customers),
            "tx_count_24h": rng.integers(0, 8, size=num_customers),
            "tx_count_7d": rng.integers(1, 35, size=num_customers),
            "loc_delta_mavg_7d": rng.uniform(0.1, 15.0, size=num_customers),
        }
    )

    app_cust_indices = np.arange(num_apps) % num_customers
    app_timestamps = [base_time + timedelta(hours=6 * (i + 1)) for i in range(num_apps)]
    dti = rng.uniform(0.05, 0.75, size=num_apps)
    util = rng.uniform(0.05, 0.90, size=num_apps)
    delinq = rng.integers(0, 4, size=num_apps)
    pub_rec = (rng.random(num_apps) < 0.25).astype(np.int64)
    loan_amount = rng.uniform(5_000.0, 60_000.0, size=num_apps)

    risk_score = 2.6 * dti + 1.8 * util + 0.65 * delinq + 0.9 * pub_rec - 2.35
    labels = (risk_score > 0.0).astype(np.int64)
    flip_mask = rng.random(num_apps) < 0.04
    labels = np.where(flip_mask, 1 - labels, labels).astype(np.int64)

    apps = pd.DataFrame(
        {
            "application_id": [f"{application_id_prefix}{i:05d}" for i in range(num_apps)],
            "customer_id": [cust_ids[idx] for idx in app_cust_indices],
            "event_timestamp": app_timestamps,
            "loan_amount": loan_amount,
            "loan_term_months": rng.choice([12, 24, 36, 48, 60], size=num_apps),
            "dti_ratio": dti,
            "existing_delinquencies": delinq,
            "utilization_ratio": util,
            "pub_rec_flag": pub_rec,
            "default_label": labels,
        }
    )

    store.write_feature_group(
        "customer_profiles", profiles, schema_hash=CUSTOMER_PROFILES_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "card_window_aggs", aggs, schema_hash=CARD_WINDOW_AGGS_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "credit_applications", apps, schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash()
    )
    return apps


def _train_and_promote_champion(
    store: FeatureStore,
    registry: InMemoryModelRegistry | MlflowModelRegistry,
    artifact_dir: Path,
) -> RegisteredModel:
    training_result = TrainingPipeline(store, registry, artifact_dir=artifact_dir).train()
    assert training_result.gate_passed is True
    assert training_result.promoted is True
    champion = registry.get_champion("credit_risk_batch")
    assert champion is not None
    return champion


def test_load_credit_risk_config_matches_training_and_gate_defaults() -> None:
    assert _CONFIG_PATH.is_file()
    assert not (_REPO_ROOT / "configs" / "fraud.yaml").exists()
    assert not (_REPO_ROOT / "configs" / "monitoring.yaml").exists()

    raw_yaml = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw_yaml, dict)

    train_sig = inspect.signature(TrainingPipeline.train)
    assert raw_yaml["training"] == {
        "test_size": train_sig.parameters["test_size"].default,
        "random_state": train_sig.parameters["random_state"].default,
        "num_boost_round": train_sig.parameters["num_boost_round"].default,
    }
    assert raw_yaml["validation_gate"] == asdict(CreditRiskGateConfig())

    config = load_credit_risk_config(_CONFIG_PATH)
    assert config == BatchCreditRiskConfig(
        model_name="credit_risk_batch",
        feature_view_name="credit_applications",
        feature_view_version="v1",
        feature_groups=("customer_profiles", "card_window_aggs", "credit_applications"),
        decision_threshold=0.5,
        low_risk_max=0.30,
        medium_risk_max=0.60,
        output_dir=Path("artifacts/predictions/credit_risk_batch"),
    )


def test_assign_risk_band_boundaries_and_config_validation(tmp_path: Path) -> None:
    assert assign_risk_band(0.0) == "low"
    assert assign_risk_band(0.2999) == "low"
    assert assign_risk_band(0.30) == "medium"
    assert assign_risk_band(0.5999) == "medium"
    assert assign_risk_band(0.60) == "high"
    assert assign_risk_band(1.0) == "high"

    for invalid_prob in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            assign_risk_band(invalid_prob)

    with pytest.raises(ValueError):
        BatchCreditRiskConfig(low_risk_max=0.60, medium_risk_max=0.60)
    with pytest.raises(ValueError):
        BatchCreditRiskConfig(decision_threshold=1.5)
    with pytest.raises(ValueError):
        BatchCreditRiskConfig(model_name="   ")
    with pytest.raises(FileNotFoundError):
        load_credit_risk_config(tmp_path / "missing.yaml")


def test_batch_scorer_in_memory_round_trip_emits_validated_artifacts_and_provenance(
    tmp_path: Path,
) -> None:
    store = InMemoryFeatureStore()
    apps = _populate_separable_credit_store(store, num_customers=160, num_apps=400, seed=19)
    registry = InMemoryModelRegistry()
    champion = _train_and_promote_champion(store, registry, tmp_path / "models")

    fixed_now = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    out_dir = tmp_path / "predictions"
    config = load_credit_risk_config(_CONFIG_PATH, output_dir_override=out_dir)

    scorer = CreditRiskBatchScorer(store, registry, config=config, clock=lambda: fixed_now)
    result = scorer.score()

    payload = result.to_dict()
    assert payload["model_name"] == "credit_risk_batch"
    assert payload["model_version"] == champion.version
    assert payload["run_id"] == champion.run_id
    assert payload["feature_view_name"] == "credit_applications"
    assert payload["feature_view_version"] == "v1"
    assert payload["feature_schema_hash"] == champion.feature_schema_hash
    assert payload["rows_scored"] == len(apps)
    assert payload["registry_backend"] == "in_memory"
    assert payload["scored_at"] == fixed_now.isoformat()

    versioned_path = Path(result.predictions_path)
    latest_path = Path(result.latest_predictions_path)
    summary_path = Path(result.summary_path)
    report_path = Path(result.report_path)

    assert versioned_path.name == f"predictions_v{champion.version}_20260201T120000Z.parquet"
    assert latest_path.name == "latest_predictions.parquet"
    assert summary_path.name == "portfolio_summary.json"
    assert report_path.name == "portfolio_report.html"
    assert all(p.is_file() for p in (versioned_path, latest_path, summary_path, report_path))
    assert list(out_dir.glob("*.tmp")) == []

    scored_df = pd.read_parquet(versioned_path)
    latest_df = pd.read_parquet(latest_path)
    assert list(scored_df.columns) == list(BATCH_CREDIT_RISK_OUTPUT_COLUMNS)
    validate_batch_credit_risk_outputs(scored_df)
    pd.testing.assert_frame_equal(scored_df, latest_df)
    assert set(scored_df["model_version"].unique()) == {champion.version}
    assert set(scored_df["feature_view_version"].unique()) == {"v1"}
    assert set(scored_df["risk_band"].unique()).issubset(set(RISK_BAND_VALUES))

    # Verify exact ONNX parity against direct TabularPreprocessor + onnxruntime.InferenceSession
    credit_apps = store.read_feature_group("credit_applications")
    spine = (
        credit_apps.loc[:, ["application_id", "customer_id", EVENT_TIMESTAMP_COL]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    joined = store.get_historical_features(
        spine,
        ["customer_profiles", "card_window_aggs", "credit_applications"],
        exclude_labels=True,
    )
    preprocessor = TabularPreprocessor.load(champion.preprocessor_path)
    X_eval = preprocessor.transform_features(joined)
    session = ort.InferenceSession(champion.onnx_model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    raw_outputs = session.run(None, {input_name: X_eval.astype(np.float32)})
    expected_probs = np.asarray(raw_outputs[1], dtype=np.float64)[:, 1]
    assert np.allclose(scored_df["default_probability"].to_numpy(), expected_probs, atol=1e-12)

    # Verify portfolio_summary.json accuracy
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["model_version"] == champion.version
    assert summary["feature_view_version"] == "v1"
    assert summary["feature_schema_hash"] == champion.feature_schema_hash
    assert summary["rows_scored"] == len(scored_df)
    assert summary["predicted_defaults"] == int(scored_df["predicted_default"].sum())
    assert summary["risk_band_counts"] == {
        band: int((scored_df["risk_band"] == band).sum()) for band in RISK_BAND_VALUES
    }

    # Verify self-contained static HTML without external CDNs or script tags
    html_text = report_path.read_text(encoding="utf-8")
    assert "<script" not in html_text.lower()
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()
    assert str(champion.version) in html_text
    assert champion.run_id in html_text


def test_batch_inference_cli_round_trip_with_feast_and_mlflow_sqlite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_dir = tmp_path / "feast_repo"
    data_dir = tmp_path / "feast_data"
    model_dir = tmp_path / "models"
    out_dir = tmp_path / "predictions"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    feast_store = FeastFeatureStore(repo_path=repo_dir, data_dir=data_dir)
    _populate_separable_credit_store(feast_store, num_customers=120, num_apps=240, seed=29)

    registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="banking_fti_test",
        environment="local",
        artifact_cache_dir=tmp_path / "train_cache",
    )
    champion = _train_and_promote_champion(feast_store, registry, model_dir)

    # Delete raw training artifact directory so scoring must hydrate from MLflow tracking store
    shutil.rmtree(model_dir)
    shutil.rmtree(tmp_path / "train_cache")

    exit_code = scorer_mod.main(
        [
            "--config",
            str(_CONFIG_PATH),
            "--repo-path",
            str(repo_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--mlflow-tracking-uri",
            tracking_uri,
            "--mlflow-experiment",
            "banking_fti_test",
            "--mlflow-environment",
            "local",
        ]
    )
    assert exit_code == 0

    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["registry_backend"] == "mlflow"
    assert cli_payload["model_version"] == champion.version
    assert cli_payload["feature_view_version"] == "v1"
    assert cli_payload["rows_scored"] == 240

    scored_df = pd.read_parquet(Path(str(cli_payload["latest_predictions_path"])))
    validate_batch_credit_risk_outputs(scored_df)
    assert Path(str(cli_payload["predictions_path"])).is_file()
    assert Path(str(cli_payload["summary_path"])).is_file()
    assert Path(str(cli_payload["report_path"])).is_file()
    assert list(out_dir.glob("*.tmp")) == []


def test_batch_scorer_failure_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryFeatureStore()
    _populate_separable_credit_store(store, num_customers=120, num_apps=240, seed=31)
    empty_registry = InMemoryModelRegistry()
    config = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "preds")

    # 1. Missing @champion (raises RuntimeError in Python API, returns 1 in CLI)
    with pytest.raises(RuntimeError, match="champion"):
        CreditRiskBatchScorer(store, empty_registry, config=config).score()

    exit_code = scorer_mod.main(
        [
            "--config",
            str(_CONFIG_PATH),
            "--repo-path",
            str(tmp_path / "empty_feast_repo"),
            "--data-dir",
            str(tmp_path / "empty_feast_data"),
            "--output-dir",
            str(tmp_path / "cli_preds"),
        ]
    )
    assert exit_code == 1
    assert "champion" in capsys.readouterr().err.lower()

    # Train real champion for subsequent failure mode tests
    registry = InMemoryModelRegistry()
    champion = _train_and_promote_champion(store, registry, tmp_path / "models")

    # 2. Missing ONNX or preprocessor artifact files
    missing_onnx_reg = InMemoryModelRegistry()
    bad_onnx = replace(champion, onnx_model_path=str(tmp_path / "does_not_exist.onnx"))
    registered_bad = missing_onnx_reg.register_challenger(bad_onnx)
    missing_onnx_reg.promote_to_champion(
        "credit_risk_batch", registered_bad.version, validation_passed=True
    )
    with pytest.raises(FileNotFoundError):
        CreditRiskBatchScorer(store, missing_onnx_reg, config=config).score()

    missing_prep_reg = InMemoryModelRegistry()
    bad_prep = replace(champion, preprocessor_path=str(tmp_path / "missing_prep.joblib"))
    registered_prep = missing_prep_reg.register_challenger(bad_prep)
    missing_prep_reg.promote_to_champion(
        "credit_risk_batch", registered_prep.version, validation_passed=True
    )
    with pytest.raises(FileNotFoundError):
        CreditRiskBatchScorer(store, missing_prep_reg, config=config).score()

    # 3. feature_view_version mismatch
    mismatch_fv_reg = InMemoryModelRegistry()
    bad_fv = replace(champion, feature_view_version="v2")
    registered_fv = mismatch_fv_reg.register_challenger(bad_fv)
    mismatch_fv_reg.promote_to_champion(
        "credit_risk_batch", registered_fv.version, validation_passed=True
    )
    with pytest.raises(ValueError, match="feature_view_version"):
        CreditRiskBatchScorer(store, mismatch_fv_reg, config=config).score()

    # 4. Combined feature_schema_hash mismatch
    mismatch_hash_reg = InMemoryModelRegistry()
    bad_hash = replace(champion, feature_schema_hash="0" * 64)
    registered_hash = mismatch_hash_reg.register_challenger(bad_hash)
    mismatch_hash_reg.promote_to_champion(
        "credit_risk_batch", registered_hash.version, validation_passed=True
    )
    with pytest.raises(SchemaMismatchError):
        CreditRiskBatchScorer(store, mismatch_hash_reg, config=config).score()

    # 5. FeatureStore.get_schema_hash returning None or mismatched hash
    empty_store = InMemoryFeatureStore()
    with pytest.raises(SchemaMismatchError):
        CreditRiskBatchScorer(empty_store, registry, config=config).score()

    monkeypatch.setattr(store, "get_schema_hash", lambda _group: "stale-hash")
    with pytest.raises(SchemaMismatchError):
        CreditRiskBatchScorer(store, registry, config=config).score()
    monkeypatch.undo()

    # 6. Empty credit_applications / empty entity_df
    empty_apps_df = CREDIT_APPLICATIONS_CONTRACT.empty_frame()
    with pytest.raises(ValueError, match="empty"):
        CreditRiskBatchScorer(store, registry, config=config).score(entity_df=empty_apps_df)

    # 7. Invalid feature inputs rejected by Pandera schema
    bad_apps = store.read_feature_group("credit_applications").copy()
    bad_apps.loc[0, "dti_ratio"] = -1.0
    bad_store = InMemoryFeatureStore()
    bad_store.write_feature_group(
        "customer_profiles",
        store.read_feature_group("customer_profiles"),
        schema_hash=CUSTOMER_PROFILES_CONTRACT.schema_hash(),
    )
    bad_store.write_feature_group(
        "card_window_aggs",
        store.read_feature_group("card_window_aggs"),
        schema_hash=CARD_WINDOW_AGGS_CONTRACT.schema_hash(),
    )
    bad_store.write_feature_group(
        "credit_applications",
        bad_apps,
        schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash(),
    )
    with pytest.raises(SchemaValidationError):
        CreditRiskBatchScorer(bad_store, registry, config=config).score()


def test_portfolio_report_html_escapes_xss_payloads(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    _populate_separable_credit_store(
        store,
        num_customers=120,
        num_apps=240,
        seed=41,
        application_id_prefix='<script>alert("app")</script>-',
        customer_id_prefix='<img src=x onerror=alert("cust")>-',
    )
    base_registry = InMemoryModelRegistry()
    champion = _train_and_promote_champion(store, base_registry, tmp_path / "models")

    xss_fv = '<script>alert("fv")</script>'
    xss_run = '<script>alert("run")</script>'
    xss_registry = InMemoryModelRegistry()
    xss_model = replace(
        champion,
        run_id=xss_run,
        feature_view_version=xss_fv,
        feature_schema_hash=compute_combined_schema_hash(
            [
                CUSTOMER_PROFILES_CONTRACT,
                CARD_WINDOW_AGGS_CONTRACT,
                CREDIT_APPLICATIONS_CONTRACT,
            ]
        ),
    )
    reg_xss = xss_registry.register_challenger(xss_model)
    xss_registry.promote_to_champion("credit_risk_batch", reg_xss.version, validation_passed=True)

    out_dir = tmp_path / "xss_preds"
    config = BatchCreditRiskConfig(
        feature_view_version=xss_fv,
        output_dir=out_dir,
    )
    result = CreditRiskBatchScorer(store, xss_registry, config=config).score()
    html_text = Path(result.report_path).read_text(encoding="utf-8")

    assert "<script>" not in html_text
    assert "<img " not in html_text
    assert "&lt;script&gt;alert(&quot;fv&quot;)&lt;/script&gt;" in html_text
    assert "&lt;script&gt;alert(&quot;run&quot;)&lt;/script&gt;" in html_text


def test_portfolio_report_html_is_deterministic_across_scoring_runs(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    _populate_separable_credit_store(store, num_customers=160, num_apps=400, seed=19)
    registry = InMemoryModelRegistry()
    _train_and_promote_champion(store, registry, tmp_path / "models")

    fixed_now = datetime(2026, 2, 2, 9, 0, 0, tzinfo=UTC)
    first = CreditRiskBatchScorer(
        store,
        registry,
        config=load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "preds_a"),
        clock=lambda: fixed_now,
    ).score()
    second = CreditRiskBatchScorer(
        store,
        registry,
        config=load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "preds_b"),
        clock=lambda: fixed_now,
    ).score()

    assert Path(first.report_path).read_text(encoding="utf-8") == Path(
        second.report_path
    ).read_text(encoding="utf-8")


def test_batch_scorer_projects_entity_df_and_rejects_invalid_probabilities(
    tmp_path: Path,
) -> None:
    store = InMemoryFeatureStore()
    apps = _populate_separable_credit_store(store, num_customers=160, num_apps=400, seed=43)
    registry = InMemoryModelRegistry()
    _train_and_promote_champion(store, registry, tmp_path / "models")

    # Supplied entity_df includes cc_num and default_label; scorer must project strictly to spine
    dirty_entity_df = apps.head(15).copy()
    dirty_entity_df["cc_num"] = "4000000000000000"
    config = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "preds")
    result = CreditRiskBatchScorer(store, registry, config=config).score(entity_df=dirty_entity_df)
    assert result.rows_scored == 15

    # Invalid ONNX probability outputs must fail fast
    with pytest.raises(ValueError, match="non-finite"):
        scorer_mod._extract_default_probabilities(
            [np.array([0]), np.array([[0.5, np.nan]])], expected_rows=1
        )
    with pytest.raises(ValueError, match="outside"):
        scorer_mod._extract_default_probabilities(
            [np.array([0]), np.array([[-0.5, 1.5]])], expected_rows=1
        )
