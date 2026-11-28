"""Tier 3 import-isolation tests verifying zero ML training/serving libs in Feature & Inference."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from banking_fti.adapters.feast_store import FeastFeatureStore
from banking_fti.adapters.mlflow_registry import MlflowModelRegistry
from banking_fti.core.contracts import (
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
)
from banking_fti.ports.feature_store import FeatureStore

FORBIDDEN_LIBRARIES = frozenset(
    {
        "xgboost",
        "lightgbm",
        "onnxmltools",
        "onnxruntime",
        "tensorflow",
        "torch",
    }
)

FORBIDDEN_INFERENCE_ROOTS = frozenset(
    {
        "xgboost",
        "lightgbm",
        "onnxmltools",
        "skl2onnx",
        "tensorflow",
        "torch",
    }
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"
_MODULES_SENTINEL = "MODULES_JSON:"


def _top_level_module(name: str) -> str:
    return name.split(".", maxsplit=1)[0]


def _is_forbidden_inference_module(name: str) -> bool:
    normalized = name.strip()
    if not normalized:
        return False
    if _top_level_module(normalized) in FORBIDDEN_INFERENCE_ROOTS:
        return True
    return normalized == "banking_fti.training" or normalized.startswith("banking_fti.training.")


def _prepare_sqlite_mlflow_champion(tmp_path: Path) -> tuple[Path, Path, str, Path]:
    pytest.importorskip("lightgbm")
    from banking_fti.training.pipeline import TrainingPipeline

    repo_dir = tmp_path / "feast_repo"
    data_dir = tmp_path / "feast_data"
    model_dir = tmp_path / "models"
    train_cache = tmp_path / "train_cache"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    store: FeatureStore = FeastFeatureStore(repo_path=repo_dir, data_dir=data_dir)
    rng = np.random.default_rng(71)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    num_customers = 120
    num_apps = 240
    tiers = np.array([35_000.0, 75_000.0, 130_000.0])
    incomes = np.array([tiers[i % 3] + rng.uniform(-5000.0, 5000.0) for i in range(num_customers)])
    home_choices = np.array(["RENT", "MORTGAGE", "OWN", "OTHER"])
    cust_ids = [f"CUST-{i:04d}" for i in range(num_customers)]

    profiles = pd.DataFrame(
        {
            "customer_id": cust_ids,
            "event_timestamp": [base_time] * num_customers,
            "age_years": rng.integers(23, 68, size=num_customers),
            "income_annual": incomes,
            "employment_years": rng.uniform(1.0, 25.0, size=num_customers),
            "home_ownership": [home_choices[i % 4] for i in range(num_customers)],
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
    dti = rng.uniform(0.05, 0.75, size=num_apps)
    util = rng.uniform(0.05, 0.90, size=num_apps)
    delinq = rng.integers(0, 4, size=num_apps)
    pub_rec = (rng.random(num_apps) < 0.25).astype(np.int64)
    risk_score = 2.6 * dti + 1.8 * util + 0.65 * delinq + 0.9 * pub_rec - 2.35
    labels = (risk_score > 0.0).astype(np.int64)
    labels = np.where(rng.random(num_apps) < 0.04, 1 - labels, labels).astype(np.int64)
    apps = pd.DataFrame(
        {
            "application_id": [f"APP-{i:05d}" for i in range(num_apps)],
            "customer_id": [cust_ids[idx] for idx in app_cust_indices],
            "event_timestamp": [base_time + timedelta(hours=6 * (i + 1)) for i in range(num_apps)],
            "loan_amount": rng.uniform(5_000.0, 60_000.0, size=num_apps),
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

    registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="banking_fti_isolation_test",
        environment="local",
        artifact_cache_dir=train_cache,
    )
    train_result = TrainingPipeline(store, registry, artifact_dir=model_dir).train()
    assert train_result.gate_passed is True
    assert train_result.promoted is True

    shutil.rmtree(model_dir)
    shutil.rmtree(train_cache)
    serve_cache = tmp_path / "serve_cache"
    return repo_dir, data_dir, tracking_uri, serve_cache


def _parse_subprocess_modules(stdout: str) -> list[str]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_MODULES_SENTINEL):
            payload = line.removeprefix(_MODULES_SENTINEL)
            parsed = json.loads(payload)
            assert isinstance(parsed, list)
            return [str(item) for item in parsed]
    raise AssertionError(f"Expected {_MODULES_SENTINEL} sentinel in subprocess output:\n{stdout}")


def test_feature_pipeline_runtime_never_imports_ml_training_or_serving_libs(
    tmp_path: Path,
) -> None:
    feast_repo = tmp_path / "feast_repo"
    snippet = (
        "import sys\n"
        "from datetime import datetime, timezone\n"
        "from banking_fti.adapters.feast_store import FeastFeatureStore\n"
        "from banking_fti.adapters.in_memory import InMemoryFeatureStore\n"
        "from banking_fti.core import contracts, validation\n"
        "from banking_fti.features import causal_aggs, pipeline, simulator\n"
        "from banking_fti.ports import feature_store\n"
        "cfg = simulator.SimulatorConfig(num_customers=10, backfill_days=7)\n"
        "sim = simulator.BankingEventSimulator(cfg)\n"
        "batch = sim.generate_backfill(end_time=datetime(2026, 1, 1, tzinfo=timezone.utc))\n"
        "fp = pipeline.FeaturePipeline(InMemoryFeatureStore())\n"
        "fp.run_batch(batch)\n"
        f"feast_store = FeastFeatureStore({str(feast_repo)!r})\n"
        "pipeline.FeaturePipeline(feast_store).run_batch(batch)\n"
        "loaded = sorted(name for name in sys.modules)\n"
        "print('\\n'.join(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded_roots = {_top_level_module(mod) for mod in proc.stdout.splitlines() if mod}
    violations = sorted(loaded_roots & FORBIDDEN_LIBRARIES)
    assert violations == []


def test_feature_runtime_source_files_contain_no_forbidden_imports() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    package_root = repo_root / "src" / "banking_fti"
    runtime_dirs = ("core", "ports", "adapters", "features")

    violations: list[str] = []
    for subdir in runtime_dirs:
        for py_file in sorted((package_root / subdir).rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if _top_level_module(alias.name) in FORBIDDEN_LIBRARIES:
                            violations.append(f"{py_file}: import {alias.name}")
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module is not None
                    and _top_level_module(node.module) in FORBIDDEN_LIBRARIES
                ):
                    violations.append(f"{py_file}: from {node.module} import ...")

    assert violations == []


def test_batch_inference_runtime_never_imports_training_libs(tmp_path: Path) -> None:
    repo_dir, data_dir, tracking_uri, serve_cache = _prepare_sqlite_mlflow_champion(tmp_path)
    out_dir = tmp_path / "batch_preds"

    snippet = (
        "import json, sys\n"
        "from banking_fti.inference.batch.credit_risk_scorer import run_stage1_batch_inference\n"
        "result = run_stage1_batch_inference(\n"
        f"    config_path={str(_CONFIG_PATH)!r},\n"
        f"    repo_path={str(repo_dir)!r},\n"
        f"    data_dir={str(data_dir)!r},\n"
        f"    output_dir={str(out_dir)!r},\n"
        f"    mlflow_tracking_uri={tracking_uri!r},\n"
        "    mlflow_experiment='banking_fti_isolation_test',\n"
        "    mlflow_environment='local',\n"
        f"    mlflow_artifact_cache_dir={str(serve_cache)!r},\n"
        ")\n"
        "assert result.rows_scored == 240\n"
        "print('MODULES_JSON:' + json.dumps(sorted(sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded_modules = _parse_subprocess_modules(proc.stdout)
    violations = [mod for mod in loaded_modules if _is_forbidden_inference_module(mod)]
    assert violations == []


def _resolve_import_from(py_file: Path, src_root: Path, node: ast.ImportFrom) -> list[str]:
    rel_parts = py_file.relative_to(src_root).with_suffix("").parts
    pkg_parts = list(rel_parts[:-1])
    if node.level > 0:
        up = node.level - 1
        base_parts = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
        if node.module:
            base_parts = [*base_parts, *node.module.split(".")]
        base_module = ".".join(base_parts)
    else:
        base_module = node.module or ""

    targets: list[str] = []
    if base_module:
        targets.append(base_module)
    for alias in node.names:
        if alias.name == "*":
            continue
        targets.append(f"{base_module}.{alias.name}" if base_module else alias.name)
    return targets


def test_inference_source_files_contain_no_forbidden_imports() -> None:
    src_root = _REPO_ROOT / "src"
    inference_root = src_root / "banking_fti" / "inference"
    py_files = sorted(inference_root.rglob("*.py"))
    rel_paths = {py_file.relative_to(inference_root).as_posix() for py_file in py_files}
    assert "batch/credit_risk_scorer.py" in rel_paths
    assert not (inference_root / "online").exists()

    violations: list[str] = []
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_inference_module(alias.name):
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                for target in _resolve_import_from(py_file, src_root, node):
                    if _is_forbidden_inference_module(target):
                        violations.append(f"{py_file}: from ... import ({target})")
            elif isinstance(node, ast.Call):
                func = node.func
                is_dynamic_import = (
                    isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}
                ) or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "import_module"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "importlib"
                )
                if is_dynamic_import:
                    if (
                        node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        if _is_forbidden_inference_module(node.args[0].value):
                            violations.append(f"{py_file}: dynamic import {node.args[0].value}")
                    else:
                        violations.append(f"{py_file}: non-literal dynamic import call")

    assert violations == []
