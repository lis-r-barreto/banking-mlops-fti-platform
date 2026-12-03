"""Tier 3 tests for Stage 1 containerized Feast, Feature Pipeline CLI, and Notebook."""

from __future__ import annotations

import configparser
import json
import os
import tomllib
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from banking_fti.adapters import FeastFeatureStore
from banking_fti.features import pipeline as feature_pipeline_mod

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_CONTAINER_TOKENS = (
    "--extra train",
    "--extra serve",
    "xgboost",
    "lightgbm",
    "onnxmltools",
    "onnxruntime",
    "tensorflow",
    "torch",
)
_CLOUD_SECRET_PREFIXES = ("AWS_", "DAGSHUB_", "COLAB_", "RENDER_", "NEON_")


def test_feature_pipeline_cli_runs_backfill_and_incremental_drift_into_feast(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_dir = tmp_path / "feast_repo"
    data_dir = tmp_path / "feast_data"

    exit_code = feature_pipeline_mod.main(
        [
            "--data-source",
            "simulator",
            "--repo-path",
            str(repo_dir),
            "--data-dir",
            str(data_dir),
            "--num-customers",
            "15",
            "--backfill-days",
            "14",
            "--incremental-batches",
            "1",
            "--simulate-drift",
        ]
    )
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["batches_run"] == 2
    assert payload["drift_detected"] is True
    assert payload["rows_written"]["customer_profiles"] == 30
    assert (data_dir / "customer_profiles.parquet").exists()
    assert (data_dir / "card_window_aggs.parquet").exists()
    assert (data_dir / "credit_applications.parquet").exists()
    assert (data_dir / "registry.db").exists()


def test_stage1_dockerfiles_and_compose_wire_lean_fti_stack() -> None:
    required_files = [
        _REPO_ROOT / ".dockerignore",
        _REPO_ROOT / "docker" / "Dockerfile.airflow",
        _REPO_ROOT / "docker" / "Dockerfile.feature",
        _REPO_ROOT / "docker" / "Dockerfile.serve",
        _REPO_ROOT / "docker" / "Dockerfile.train",
        _REPO_ROOT / "docker-compose.yml",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required container file: {path}"

    removed_dockerfiles = [
        _REPO_ROOT / "docker" / "Dockerfile.feast",
        _REPO_ROOT / "docker" / "Dockerfile.feast-ui",
        _REPO_ROOT / "docker" / "Dockerfile.mlflow",
        _REPO_ROOT / "docker" / "Dockerfile.notebook",
    ]
    for path in removed_dockerfiles:
        assert not path.exists(), f"Auxiliary Dockerfile should be removed: {path}"

    airflow_dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.airflow").read_text(encoding="utf-8")
    assert "apache/airflow:2.11.2" in airflow_dockerfile
    assert "USER root" not in airflow_dockerfile
    assert "COPY --chown=airflow:0 configs ./configs" in airflow_dockerfile
    assert "--extra feature --extra train --extra serve" in airflow_dockerfile
    assert "banking_fti.orchestration" not in airflow_dockerfile

    feature_dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.feature").read_text(encoding="utf-8")
    assert "--extra feature" in feature_dockerfile
    assert "feast" in feature_dockerfile and "apply" in feature_dockerfile
    assert "banking_fti.features.pipeline" in feature_dockerfile
    for forbidden in _FORBIDDEN_CONTAINER_TOKENS:
        assert forbidden not in feature_dockerfile

    train_dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.train").read_text(encoding="utf-8")
    assert "libgomp1" in train_dockerfile
    assert "--extra feature --extra train" in train_dockerfile
    assert "banking_fti.training.pipeline" in train_dockerfile

    serve_dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.serve").read_text(encoding="utf-8")
    assert "libgomp1" in serve_dockerfile
    assert "COPY configs ./configs" in serve_dockerfile
    assert "--extra feature --extra serve" in serve_dockerfile
    assert "banking_fti.inference.batch.credit_risk_scorer" in serve_dockerfile
    for forbidden in (*_FORBIDDEN_CONTAINER_TOKENS, "skl2onnx"):
        if forbidden in {"--extra serve", "onnxruntime"}:
            continue
        assert forbidden not in serve_dockerfile

    pyproject_data = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    serve_deps = pyproject_data["project"]["optional-dependencies"]["serve"]
    serve_dep_names = {dep.split(">=")[0].split("<")[0].split("==")[0] for dep in serve_deps}
    assert {"onnxruntime", "pyyaml", "scikit-learn", "mlflow-skinny"}.issubset(serve_dep_names)
    assert serve_dep_names.isdisjoint(
        {"xgboost", "lightgbm", "onnxmltools", "skl2onnx", "tensorflow", "torch"}
    )

    compose = yaml.safe_load((_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "feast_data" in compose["volumes"]
    assert "model_artifacts" in compose["volumes"]
    assert "mlflow_data" in compose["volumes"]
    assert "prediction_artifacts" in compose["volumes"]
    assert "airflow_postgres_data" in compose["volumes"]
    assert "airflow_logs" in compose["volumes"]
    assert "airflow_plugins" in compose["volumes"]

    services = compose["services"]
    assert set(services.keys()) == {
        "airflow",
        "airflow-postgres",
        "feature",
        "mlflow",
        "serve-batch",
        "static-serve",
        "train",
    }

    for svc_name in ("feature", "train", "serve-batch"):
        assert "feast_data:/app/feature_repo/data" in services[svc_name]["volumes"]
        env_entries = services[svc_name].get("environment", {})
        env_keys = list(env_entries.keys()) if isinstance(env_entries, dict) else list(env_entries)
        for key in env_keys:
            assert not any(str(key).startswith(prefix) for prefix in _CLOUD_SECRET_PREFIXES)

    mlflow_svc = services["mlflow"]
    assert "build" not in mlflow_svc
    assert str(mlflow_svc.get("image", "")).startswith("ghcr.io/mlflow/mlflow:")
    assert "5000:5000" in mlflow_svc["ports"]
    assert "mlflow_data:/mlflow" in mlflow_svc["volumes"]
    assert "healthcheck" in mlflow_svc
    mlflow_env = mlflow_svc.get("environment", {})
    mlflow_env_keys = list(mlflow_env.keys()) if isinstance(mlflow_env, dict) else list(mlflow_env)
    for key in mlflow_env_keys:
        assert not any(str(key).startswith(prefix) for prefix in _CLOUD_SECRET_PREFIXES)

    assert "depends_on" not in services["feature"]
    assert (
        services["train"]["depends_on"]["feature"]["condition"] == "service_completed_successfully"
    )
    assert services["train"]["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert "model_artifacts:/app/artifacts/models" in services["train"]["volumes"]
    assert services["train"]["environment"]["MODEL_ARTIFACT_DIR"] == "/app/artifacts/models"
    assert services["train"]["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert services["train"]["environment"]["MLFLOW_UI_URL"] == "http://localhost:5000"
    assert services["train"]["environment"]["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] == "true"

    serve_batch_svc = services["serve-batch"]
    assert serve_batch_svc["depends_on"]["feature"]["condition"] == "service_completed_successfully"
    assert serve_batch_svc["depends_on"]["train"]["condition"] == "service_completed_successfully"
    assert serve_batch_svc["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert "prediction_artifacts:/app/artifacts/predictions" in serve_batch_svc["volumes"]
    assert (
        serve_batch_svc["environment"]["CREDIT_RISK_CONFIG_PATH"] == "/app/configs/credit_risk.yaml"
    )
    assert (
        serve_batch_svc["environment"]["PREDICTION_OUTPUT_DIR"]
        == "/app/artifacts/predictions/credit_risk_batch"
    )
    assert serve_batch_svc["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert serve_batch_svc["environment"]["MLFLOW_UI_URL"] == "http://localhost:5000"
    assert serve_batch_svc["environment"]["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] == "true"

    airflow_svc = services["airflow"]
    assert airflow_svc["build"]["context"] == "."
    assert airflow_svc["build"]["dockerfile"] == "docker/Dockerfile.airflow"
    assert airflow_svc["image"] == "banking-fti-airflow:local"
    assert airflow_svc["depends_on"]["airflow-postgres"]["condition"] == "service_healthy"
    assert airflow_svc["environment"]["AIRFLOW__CORE__EXECUTOR"] == "LocalExecutor"
    assert "airflow-postgres:5432" in str(
        airflow_svc["environment"]["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"]
    )
    assert airflow_svc["environment"]["AIRFLOW__CORE__DAGS_FOLDER"] == "/opt/airflow/dags"
    assert "8080:8080" in airflow_svc["ports"]
    assert airflow_svc["command"] == ["standalone"]
    assert "./dags:/opt/airflow/dags" in airflow_svc["volumes"]
    assert "airflow_logs:/opt/airflow/logs" in airflow_svc["volumes"]
    assert "airflow_plugins:/opt/airflow/plugins" in airflow_svc["volumes"]
    assert (
        "prediction_artifacts:/home/airflow/banking-fti/artifacts/predictions"
        in airflow_svc["volumes"]
    )
    airflow_env = airflow_svc.get("environment", {})
    airflow_env_keys = (
        list(airflow_env.keys()) if isinstance(airflow_env, dict) else list(airflow_env)
    )
    for key in airflow_env_keys:
        assert not any(str(key).startswith(prefix) for prefix in _CLOUD_SECRET_PREFIXES)

    static_serve_svc = services["static-serve"]
    assert static_serve_svc["image"].startswith("nginx:")
    assert "8081:80" in static_serve_svc["ports"]
    assert (
        "prediction_artifacts:/usr/share/nginx/html/predictions:ro" in static_serve_svc["volumes"]
    )

    makefile_text = (_REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    for target in (
        "fetch-data:",
        "up:",
        "down:",
        "notebook:",
        "feast-ui:",
        "train:",
        "serve-batch:",
        "mlflow:",
        "airflow:",
    ):
        assert target in makefile_text

    assert compose["services"]["feature"]["environment"]["RAW_DATA_DIR"] == "/app/data/raw"
    assert (
        compose["services"]["feature"]["environment"]["FEATURE_DATA_SOURCE"]
        == "${FEATURE_DATA_SOURCE:-simulator}"
    )
    assert "./data/raw:/app/data/raw:ro" in compose["services"]["feature"]["volumes"]


def _write_sample_tutorial_csvs(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cc_nums = [f"400000000000000{i}" for i in range(1, 7)]
    pd.DataFrame(
        {
            "name": [f"Customer {i}" for i in range(1, 7)],
            "sex": ["F", "M", "F", "M", "F", "F"],
            "mail": [f"c{i}@example.com" for i in range(1, 7)],
            "birthdate": ["1988-01-01"] * 6,
            "City": ["Austin"] * 6,
            "Country": ["US"] * 6,
            "cc_num": cc_nums,
        }
    ).to_csv(raw_dir / "profiles.csv", index=False)
    pd.DataFrame({"cc_num": cc_nums, "provider": ["visa"] * 6, "expires": ["05/26"] * 6}).to_csv(
        raw_dir / "credit_cards.csv", index=False
    )
    pd.DataFrame(
        {
            "sk_id_curr": [1001, 1002, 1003, 1004, 1005, 1006],
            "target": [0, 1, 0, 1, 0, 0],
            "amt_income_total": [180000.0, 65000.0, 120000.0, 50000.0, 95000.0, 140000.0],
            "amt_credit": [450000.0, 320000.0, 240000.0, 180000.0, 300000.0, 500000.0],
            "amt_annuity": [22500.0, 16000.0, np.nan, 9000.0, 15000.0, 25000.0],
            "amt_goods_price": [400000.0, 300000.0, 220000.0, 160000.0, 280000.0, 450000.0],
            "name_housing_type": ["House / apartment", "Rented apartment"] * 3,
            "flag_own_realty": ["Y", "N"] * 3,
            "days_birth": [-12000] * 6,
            "days_employed": [-2500, -900, -1500, 365243, -3600, -800],
            "days_registration": [-3000] * 6,
            "def_30_cnt_social_circle": [0.0, 1.0, 0.0, 2.0, 0.0, 0.0],
            "amt_req_credit_bureau_year": [1.0, 4.0, 0.0, 1.0, 2.0, 0.0],
            "ext_source_2": [0.7, 0.2, 0.6, 0.2, 0.5, 0.8],
            "datetime": [f"2021-0{i}-01 00:00:00" for i in range(1, 7)],
        }
    ).to_csv(raw_dir / "applications.csv", index=False)

    tx_rows = []
    base_ts = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)
    for day in range(25):
        for idx, cc in enumerate(cc_nums):
            tx_rows.append(
                {
                    "tid": f"tx-{day}-{idx}",
                    "datetime": (base_ts + timedelta(days=day, hours=idx)).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "cc_num": cc,
                    "category": "Shopping",
                    "amount": 50.0 + (day % 5) * 3.0 + idx * 4.0,
                    "latitude": 40.7 + idx * 0.1,
                    "longitude": -74.0 - idx * 0.1,
                    "city": "New York",
                    "country": "US",
                    "fraud_label": 0,
                }
            )
    pd.DataFrame(tx_rows).to_csv(raw_dir / "transactions.csv", index=False)


def test_feature_pipeline_cli_supports_csv_data_source_and_feast_join(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir = tmp_path / "raw_csvs"
    repo_dir = tmp_path / "feast_repo"
    data_dir = tmp_path / "feast_data"
    _write_sample_tutorial_csvs(raw_dir)

    exit_code = feature_pipeline_mod.main(
        [
            "--data-source",
            "csv",
            "--raw-dir",
            str(raw_dir),
            "--repo-path",
            str(repo_dir),
            "--data-dir",
            str(data_dir),
            "--incremental-batches",
            "1",
            "--simulate-drift",
        ]
    )
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["data_source"] == "csv"
    assert payload["batches_run"] == 2
    assert payload["drift_detected"] is True

    store = FeastFeatureStore(repo_dir, data_dir=data_dir)
    apps = store.read_feature_group("credit_applications")
    joined = store.get_historical_features(
        apps.loc[:, ["application_id", "customer_id", "event_timestamp"]],
        ["customer_profiles", "card_window_aggs", "credit_applications"],
    )
    assert not joined["home_ownership"].isna().any()
    assert not joined["tx_amount_mavg_7d"].isna().any()
    assert "default_label" in joined.columns


def test_stage1_validation_notebook_executes_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notebook_path = _REPO_ROOT / "notebooks" / "01_stage1_features_and_feast.ipynb"
    assert notebook_path.exists()

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 4

    shared_dir = tmp_path / "shared_feast_data"
    sandbox_dir = tmp_path / "nb_sandbox_data"
    monkeypatch.setenv("FEAST_REPO_PATH", str(_REPO_ROOT / "feature_repo"))
    monkeypatch.setenv("FEAST_DATA_DIR", str(shared_dir))
    monkeypatch.setenv("FEAST_NOTEBOOK_SANDBOX_DIR", str(sandbox_dir))

    namespace: dict[str, object] = {}
    for cell in code_cells:
        source = "".join(cell["source"])
        exec(compile(source, str(notebook_path), "exec"), namespace)

    entities = namespace["registered_entities"]
    assert isinstance(entities, list)
    assert {"customer", "credit_card", "loan_application"}.issubset(set(entities))
    assert namespace["causal_exact_match"] is True
    assert namespace["pandera_rejected_invalid"] is True
    assert namespace["drift_detected_on_inc"] is True
    assert namespace["train_has_label"] is True
    assert namespace["batch_omits_label"] is True
    assert not (shared_dir / "credit_applications.parquet").exists()
    repo_data_dir = _REPO_ROOT / "feature_repo" / "data"
    assert not repo_data_dir.exists() or list(repo_data_dir.iterdir()) == []


def test_stage1_training_notebook_executes_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("lightgbm")
    old_notebook_path = _REPO_ROOT / "notebooks" / "02_stage1_credit_risk_training.ipynb"
    assert not old_notebook_path.exists(), "Replaced training notebook must not remain as an orphan"

    notebook_path = _REPO_ROOT / "notebooks" / "02_stage1_credit_risk_training_and_mlflow.ipynb"
    assert notebook_path.exists()

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 4

    shared_dir = tmp_path / "shared_feast_data"
    shared_art_dir = tmp_path / "shared_model_artifacts"
    sandbox_feast_dir = tmp_path / "nb_sandbox_feast"
    sandbox_art_dir = tmp_path / "nb_sandbox_artifacts"
    sandbox_mlflow_dir = tmp_path / "nb_sandbox_mlflow"
    monkeypatch.setenv("FEAST_REPO_PATH", str(_REPO_ROOT / "feature_repo"))
    monkeypatch.setenv("FEAST_DATA_DIR", str(shared_dir))
    monkeypatch.setenv("MODEL_ARTIFACT_DIR", str(shared_art_dir))
    monkeypatch.setenv("TRAINING_NOTEBOOK_SANDBOX_FEAST_DIR", str(sandbox_feast_dir))
    monkeypatch.setenv("TRAINING_NOTEBOOK_SANDBOX_ARTIFACT_DIR", str(sandbox_art_dir))
    monkeypatch.setenv("TRAINING_NOTEBOOK_SANDBOX_MLFLOW_DIR", str(sandbox_mlflow_dir))

    namespace: dict[str, object] = {}
    for cell in code_cells:
        source = "".join(cell["source"])
        exec(compile(source, str(notebook_path), "exec"), namespace)

    stdout = capsys.readouterr().out
    assert "http://mlflow:5000" not in stdout
    assert os.environ.get("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT") == "true"

    sandbox_result = namespace["sandbox_result"]
    assert sandbox_result.gate_passed is True  # type: ignore[attr-defined]
    assert sandbox_result.parity_pass is True  # type: ignore[attr-defined]
    assert namespace["onnx_scores_valid"] is True
    assert namespace["rotation_verified"] is True
    assert namespace["incompatible_rollback_blocked"] is True
    assert namespace["rollback_verified"] is True
    assert not (shared_dir / "credit_applications.parquet").exists()
    assert not (_REPO_ROOT / "mlruns").exists()
    repo_data_dir = _REPO_ROOT / "feature_repo" / "data"
    assert not repo_data_dir.exists() or list(repo_data_dir.iterdir()) == []


def test_stage1_batch_inference_notebook_executes_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("lightgbm")
    notebook_path = _REPO_ROOT / "notebooks" / "03_stage1_batch_credit_risk_inference.ipynb"
    assert notebook_path.exists()

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 4

    shared_dir = tmp_path / "shared_feast_data"
    shared_art_dir = tmp_path / "shared_model_artifacts"
    shared_pred_dir = tmp_path / "shared_prediction_artifacts"
    sandbox_dir = tmp_path / "nb_inference_sandbox"
    monkeypatch.setenv("FEAST_REPO_PATH", str(_REPO_ROOT / "feature_repo"))
    monkeypatch.setenv("FEAST_DATA_DIR", str(shared_dir))
    monkeypatch.setenv("MODEL_ARTIFACT_DIR", str(shared_art_dir))
    monkeypatch.setenv("PREDICTION_OUTPUT_DIR", str(shared_pred_dir))
    monkeypatch.setenv("CREDIT_RISK_CONFIG_PATH", str(_REPO_ROOT / "configs" / "credit_risk.yaml"))
    monkeypatch.setenv("INFERENCE_NOTEBOOK_SANDBOX_DIR", str(sandbox_dir))

    namespace: dict[str, object] = {}
    for cell in code_cells:
        source = "".join(cell["source"])
        exec(compile(source, str(notebook_path), "exec"), namespace)

    stdout = capsys.readouterr().out
    assert "http://mlflow:5000" not in stdout
    assert os.environ.get("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT") == "true"

    assert namespace["provenance_verified"] is True
    assert namespace["risk_bands_verified"] is True
    assert namespace["html_report_verified"] is True
    assert namespace["onnx_parity_verified"] is True
    assert not (shared_dir / "credit_applications.parquet").exists()
    assert not (shared_pred_dir / "latest_predictions.parquet").exists()
    assert not (_REPO_ROOT / "mlruns").exists()
    assert not (_REPO_ROOT / "artifacts").exists()
    repo_data_dir = _REPO_ROOT / "feature_repo" / "data"
    assert not repo_data_dir.exists() or list(repo_data_dir.iterdir()) == []


def test_stage1_dvc_config_tracks_params_and_parquet_lineage_without_cloud_secrets() -> None:
    from banking_fti.features.simulator import SimulatorConfig

    params_path = _REPO_ROOT / "params.yaml"
    dvc_yaml_path = _REPO_ROOT / "dvc.yaml"
    dvc_config_path = _REPO_ROOT / ".dvc" / "config"
    dvcignore_path = _REPO_ROOT / ".dvcignore"
    for path in (params_path, dvc_yaml_path, dvc_config_path, dvcignore_path):
        assert path.exists(), f"Missing required DVC config file: {path}"

    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    credit_risk_cfg = yaml.safe_load(
        (_REPO_ROOT / "configs" / "credit_risk.yaml").read_text(encoding="utf-8")
    )

    sim_defaults = asdict(SimulatorConfig())
    assert params["features"]["num_customers"] == sim_defaults["num_customers"]
    assert params["features"]["backfill_days"] == sim_defaults["backfill_days"]
    assert params["features"]["seed"] == sim_defaults["seed"]
    assert params["features"]["data_source"] == "auto"
    assert params["features"]["incremental_batches"] == 1

    assert params["credit_risk"]["model_name"] == credit_risk_cfg["model_name"]
    assert params["credit_risk"]["feature_view_name"] == credit_risk_cfg["feature_view_name"]
    assert params["credit_risk"]["feature_view_version"] == credit_risk_cfg["feature_view_version"]
    assert params["credit_risk"]["feature_groups"] == credit_risk_cfg["feature_groups"]
    assert params["credit_risk"]["training"] == credit_risk_cfg["training"]
    assert params["credit_risk"]["validation_gate"] == credit_risk_cfg["validation_gate"]
    assert params["credit_risk"]["inference"] == credit_risk_cfg["inference"]

    dvc_spec = yaml.safe_load(dvc_yaml_path.read_text(encoding="utf-8"))
    stages = dvc_spec["stages"]
    assert set(stages.keys()) == {
        "feast_apply",
        "feature_ingest",
        "train_credit_risk",
        "score_credit_risk_batch",
    }

    ingest_outs = [
        next(iter(item)) if isinstance(item, dict) else item
        for item in stages["feature_ingest"]["outs"]
    ]
    expected_parquets = {
        "feature_repo/data/customer_profiles.parquet",
        "feature_repo/data/card_window_aggs.parquet",
        "feature_repo/data/credit_applications.parquet",
    }
    assert expected_parquets.issubset(set(ingest_outs))
    assert "features.data_source" in stages["feature_ingest"]["params"]
    assert "features.num_customers" in stages["feature_ingest"]["params"]
    assert "features.seed" in stages["feature_ingest"]["params"]

    train_deps = set(stages["train_credit_risk"]["deps"])
    assert expected_parquets.issubset(train_deps)
    assert "configs/credit_risk.yaml" in train_deps
    assert "credit_risk.training" in stages["train_credit_risk"]["params"]
    assert "${credit_risk.training.test_size}" in stages["train_credit_risk"]["cmd"]
    assert "${credit_risk.training.random_state}" in stages["train_credit_risk"]["cmd"]
    assert "${credit_risk.training.num_boost_round}" in stages["train_credit_risk"]["cmd"]

    score_deps = set(stages["score_credit_risk_batch"]["deps"])
    assert expected_parquets.issubset(score_deps)
    assert "configs/credit_risk.yaml" in score_deps
    assert "credit_risk.inference.output_dir" in stages["score_credit_risk_batch"]["params"]
    assert "${credit_risk.inference.output_dir}" in stages["score_credit_risk_batch"]["cmd"]

    dvc_text = dvc_yaml_path.read_text(encoding="utf-8") + params_path.read_text(encoding="utf-8")
    for prefix in _CLOUD_SECRET_PREFIXES:
        assert prefix not in dvc_text

    parser = configparser.ConfigParser()
    parser.read_string(dvc_config_path.read_text(encoding="utf-8"))
    assert parser.has_section("core")
    config_text_upper = dvc_config_path.read_text(encoding="utf-8").upper()
    for secret_token in (*_CLOUD_SECRET_PREFIXES, "PASSWORD", "TOKEN", "SECRET"):
        assert secret_token not in config_text_upper
