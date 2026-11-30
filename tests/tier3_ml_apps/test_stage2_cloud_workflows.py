"""Tier 3 contract tests for Stage 2 Cloud PoC workflows (fp-ingest.yml & ct-train.yml)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_workflow(name: str) -> dict[Any, Any]:
    path = _REPO_ROOT / ".github" / "workflows" / name
    assert path.exists(), f"Missing workflow file: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _workflow_on(data: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML parses unquoted `on:` as boolean True under YAML 1.1
    on_block = data.get("on") if "on" in data else data.get(True)
    assert isinstance(on_block, dict)
    return on_block


def test_fp_ingest_workflow_contracts() -> None:
    wf = _load_workflow("fp-ingest.yml")
    on_block = _workflow_on(wf)

    assert "workflow_dispatch" in on_block
    assert "repository_dispatch" in on_block
    assert "schedule" not in on_block

    inputs = on_block["workflow_dispatch"]["inputs"]
    assert "simulate_drift" in inputs
    assert inputs["simulate_drift"]["type"] == "boolean"
    assert inputs["simulate_drift"]["default"] is False

    raw = (_REPO_ROOT / ".github" / "workflows" / "fp-ingest.yml").read_text(encoding="utf-8")
    assert "feast -c feature_repo apply" in raw
    assert "banking_fti.features.pipeline" in raw
    assert "--simulate-drift" in raw
    assert "dvc push" in raw
    assert "dagshub.com" in raw
    assert "new_features_ready" in raw
    assert "drift_detected" in raw
    assert "createDispatchEvent" in raw


def test_ct_train_workflow_contracts() -> None:
    wf = _load_workflow("ct-train.yml")
    on_block = _workflow_on(wf)

    assert "workflow_dispatch" in on_block
    assert "push" in on_block
    assert "repository_dispatch" in on_block
    assert "schedule" not in on_block

    dispatch_types = on_block["repository_dispatch"]["types"]
    assert set(dispatch_types) == {"new_features_ready", "drift_detected"}

    push_paths = on_block["push"]["paths"]
    assert "configs/**" in push_paths
    assert "feature_repo/**" in push_paths
    assert "src/banking_fti/training/**" in push_paths

    raw = (_REPO_ROOT / ".github" / "workflows" / "ct-train.yml").read_text(encoding="utf-8")
    assert "dvc pull" in raw
    assert "google-colab-cli" in raw
    assert "COLAB_TOKEN_JSON" in raw
    assert "colab --auth adc new" in raw
    assert "colab --auth adc exec" in raw
    assert "colab --auth adc stop" in raw
    assert ".github/scripts/colab_train.py" in raw
    assert "MPLBACKEND=Agg" in raw
    assert "colab_repo.tar.gz" in raw
    runner = (_REPO_ROOT / ".github" / "scripts" / "colab_train.py").read_text(encoding="utf-8")
    assert "banking_fti.training.pipeline" in runner
    assert "--colab-gpu-type" in runner
    assert "--cloud-metadata-json" in runner
    assert "--require-promotion" in runner
    assert "dagshub.com" in raw
    assert "cd-model.yml" in raw
    assert "model_promoted" in raw


def test_ct_train_workflow_interpolates_shell_env_vars_without_single_quotes() -> None:
    raw = (_REPO_ROOT / ".github" / "workflows" / "ct-train.yml").read_text(encoding="utf-8")
    assert "'$" not in raw


def test_colab_train_runner_script_exists_and_compiles() -> None:
    path = _REPO_ROOT / ".github" / "scripts" / "colab_train.py"
    assert path.exists()
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_ct_train_cpu_fallback_shell_is_syntactically_valid() -> None:
    wf = _load_workflow("ct-train.yml")
    steps = wf["jobs"]["continuous-train"]["steps"]
    step = next(s for s in steps if s.get("name", "").startswith("Run local CPU fallback"))
    proc = subprocess.run(["bash", "-n"], input=step["run"], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
