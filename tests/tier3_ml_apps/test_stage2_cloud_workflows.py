"""Tier 3 contract tests for Stage 2 Cloud PoC workflows (fp-ingest.yml & ct-train.yml)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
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
    script = path.read_text(encoding="utf-8")
    compile(script, str(path), "exec")
    assert "colab_env.json" in script
    assert "COLAB_RUNTIME_ID" in script
    assert "banking_fti.training.train_result" in script
    assert "train_output.log" in script
    assert "extract_result" not in script


def test_ct_train_bundles_pulled_features_and_runtime_metadata() -> None:
    wf = _load_workflow("ct-train.yml")
    steps = wf["jobs"]["continuous-train"]["steps"]
    step = next(s for s in steps if s.get("name", "").startswith("Run headless GPU"))
    run_script = step["run"]
    assert "TAR_PATHS=(src feature_repo" in run_script
    assert "TAR_PATHS+=(dvc.lock)" in run_script
    assert "--exclude='data'" not in run_script
    assert "COLAB_RUNTIME_ID" in run_script
    assert "awk '/^\\[/ {print $2; exit}'" in run_script
    assert "colab_env.json" in run_script
    assert "--env MLFLOW_TRACKING_PASSWORD" not in run_script


def test_restore_dvc_lock_script_rejects_non_string_lock(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "restore_dvc_lock.py"
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"client_payload": {"dvc": {"lock": 123}}}), encoding="utf-8")
    env = {**os.environ, "GITHUB_EVENT_PATH": str(event)}
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 1
    assert not (tmp_path / "dvc.lock").exists()


def test_restore_dvc_lock_script_rejects_oversized_lock(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "restore_dvc_lock.py"
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"client_payload": {"dvc": {"lock": "x" * 64_001}}}), encoding="utf-8"
    )
    env = {**os.environ, "GITHUB_EVENT_PATH": str(event)}
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 1
    assert not (tmp_path / "dvc.lock").exists()


def test_ct_train_cpu_fallback_shell_is_syntactically_valid() -> None:
    wf = _load_workflow("ct-train.yml")
    steps = wf["jobs"]["continuous-train"]["steps"]
    step = next(s for s in steps if s.get("name", "").startswith("Run local CPU fallback"))
    proc = subprocess.run(["bash", "-n"], input=step["run"], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr


def test_fp_ingest_propagates_dvc_lock_and_requires_dispatch_token() -> None:
    raw = (_REPO_ROOT / ".github" / "workflows" / "fp-ingest.yml").read_text(encoding="utf-8")
    assert "id: dvc_push" in raw
    assert 'echo "pushed=true" >> "$GITHUB_OUTPUT"' in raw
    assert 'echo "pushed=false" >> "$GITHUB_OUTPUT"' in raw
    assert "dvcPushed" in raw
    assert "lock: dvcLock" in raw
    assert "Require GH_DISPATCH_TOKEN" in raw
    assert "GH_DISPATCH_TOKEN" in raw
    assert "github.token" not in raw


def test_ct_train_restores_dvc_lock_before_dvc_pull() -> None:
    raw = (_REPO_ROOT / ".github" / "workflows" / "ct-train.yml").read_text(encoding="utf-8")
    assert ".github/scripts/restore_dvc_lock.py" in raw
    assert raw.index("restore_dvc_lock.py") < raw.index("dvc pull")
    assert "github.token" not in raw


def test_restore_dvc_lock_script_writes_dispatch_lock(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "restore_dvc_lock.py"
    assert script.exists()
    lock = "stages:\n  demo:\n    cmd: echo ok\n"
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"client_payload": {"dvc": {"lock": lock}}}), encoding="utf-8")
    env = {**os.environ, "GITHUB_EVENT_PATH": str(event)}
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "dvc.lock").read_text(encoding="utf-8") == lock


def test_restore_dvc_lock_script_without_dispatch_lock_writes_nothing(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "restore_dvc_lock.py"
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"client_payload": {}}), encoding="utf-8")
    env = {**os.environ, "GITHUB_EVENT_PATH": str(event)}
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "dvc.lock").exists()


def test_dvc_credentials_are_written_to_local_config_not_cli(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "write_dvc_credentials.py"
    env = {**os.environ, "DAGSHUB_USER": "dvc-user", "DAGSHUB_TOKEN": "dvc-token"}
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 0, proc.stderr
    config = tmp_path / ".dvc" / "config.local"
    text = config.read_text(encoding="utf-8")
    assert "user = dvc-user" in text
    assert "password = dvc-token" in text
    assert stat.S_IMODE(config.stat().st_mode) == 0o600
    for workflow in ("fp-ingest.yml", "ct-train.yml"):
        raw = (_REPO_ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
        assert "--local password" not in raw
        assert "write_dvc_credentials.py" in raw


def test_dvc_credentials_skip_when_secrets_are_unset(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "write_dvc_credentials.py"
    env = {**os.environ}
    env.pop("DAGSHUB_USER", None)
    env.pop("DAGSHUB_TOKEN", None)
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, text=True, capture_output=True
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / ".dvc" / "config.local").exists()


def test_ct_train_cpu_fallback_normalizes_train_result_like_colab() -> None:
    wf = _load_workflow("ct-train.yml")
    steps = wf["jobs"]["continuous-train"]["steps"]
    step = next(s for s in steps if s.get("name", "").startswith("Run local CPU fallback"))
    run_script = step["run"]
    assert "> train_output.log" in run_script
    assert "uv run python -m banking_fti.training.train_result" in run_script
    assert "--log train_output.log" in run_script
    assert "--out train_result.json" in run_script
    assert "--strict" in run_script
    assert "python .github/scripts/normalize_train_result.py" not in run_script
    assert "> train_result.json" not in run_script
    assert 'exit "$TRAIN_EXIT"' in run_script


def test_fp_ingest_skips_dispatch_when_dvc_push_was_skipped() -> None:
    raw = (_REPO_ROOT / ".github" / "workflows" / "fp-ingest.yml").read_text(encoding="utf-8")
    assert "if (!dvcPushed)" in raw
    assert "DVC push was skipped" in raw


def test_colab_runner_delegates_train_result_extraction_to_shared_module() -> None:
    runner = (_REPO_ROOT / ".github" / "scripts" / "colab_train.py").read_text(encoding="utf-8")
    assert "banking_fti.training.train_result" in runner
    assert "train_output.log" in runner
    assert "--strict" in runner


def test_cd_model_workflow_contracts() -> None:
    """cd-model.yml must run @champion credit_risk_batch scoring and publish to GitHub Pages."""
    wf = _load_workflow("cd-model.yml")
    on_block = _workflow_on(wf)

    assert "workflow_dispatch" in on_block
    assert "repository_dispatch" in on_block
    assert on_block["repository_dispatch"]["types"] == ["model_promoted"]

    inputs = on_block["workflow_dispatch"]["inputs"]
    assert inputs["model"]["type"] == "choice"
    assert inputs["model"]["default"] == "credit_risk_batch"
    assert inputs["model"]["options"] == ["credit_risk_batch"]

    raw = (_REPO_ROOT / ".github" / "workflows" / "cd-model.yml").read_text(encoding="utf-8")
    assert "credit_risk_batch" in raw
    assert "banking_fti.inference.batch.credit_risk_scorer" in raw
    assert "MLFLOW_TRACKING_URI" in raw
    assert "MLFLOW_TRACKING_USERNAME" in raw
    assert "MLFLOW_TRACKING_PASSWORD" in raw
    assert "artifacts/predictions/credit_risk_batch" in raw
    assert "portfolio_report.html" in raw
    assert "portfolio_summary.json" in raw
    assert "actions/configure-pages" in raw
    assert "actions/upload-pages-artifact" in raw
    assert "actions/deploy-pages" in raw
    assert "pages: write" in raw


def test_cd_model_workflow_assembles_static_pages_bundle() -> None:
    wf = _load_workflow("cd-model.yml")
    steps = wf["jobs"]["batch-score-and-publish"]["steps"]
    assemble_step = next(
        (
            s
            for s in steps
            if "run" in s and isinstance(s.get("run"), str) and "portfolio_report.html" in s["run"]
        ),
        None,
    )
    assert assemble_step is not None, (
        "cd-model.yml must assemble the static GitHub Pages bundle from the report."
    )
    upload_step = next(
        (s for s in steps if "actions/upload-pages-artifact" in str(s.get("uses", ""))),
        None,
    )
    assert upload_step is not None, (
        "cd-model.yml must upload the GitHub Pages static bundle artifact."
    )
    deploy_step = next(
        (s for s in steps if "actions/deploy-pages" in str(s.get("uses", ""))),
        None,
    )
    assert deploy_step is not None, "cd-model.yml must deploy the GitHub Pages static bundle."


def test_rollback_workflow_contracts() -> None:
    """rollback.yml must verify feature_view_version compatibility and roll back @champion."""
    wf = _load_workflow("rollback.yml")
    on_block = _workflow_on(wf)

    assert "workflow_dispatch" in on_block
    inputs = on_block["workflow_dispatch"]["inputs"]
    assert inputs["model"]["type"] == "choice"
    assert inputs["model"]["default"] == "credit_risk_batch"
    assert inputs["model"]["options"] == ["credit_risk_batch"]
    assert inputs["expected_feature_view_version"]["required"] is False

    raw = (_REPO_ROOT / ".github" / "workflows" / "rollback.yml").read_text(encoding="utf-8")
    assert "rollback_to_previous" in raw
    assert "feature_view_version" in raw
    assert "credit_risk_batch" in raw
    assert "MLFLOW_TRACKING_URI" in raw


def test_rollback_workflow_runs_registry_rollback_and_triggers_cd_model() -> None:
    wf = _load_workflow("rollback.yml")
    steps = wf["jobs"]["synchronized-rollback"]["steps"]

    rollback_step = next(
        (s for s in steps if "run" in s and "rollback_to_previous" in (s.get("run") or "")),
        None,
    )
    assert rollback_step is not None, (
        "rollback.yml must run the atomic @champion <- @previous rollback."
    )

    dispatch_step = next(
        (s for s in steps if "createDispatchEvent" in str(s.get("with", {}).get("script") or "")),
        None,
    )
    assert dispatch_step is not None, (
        "rollback.yml must trigger cd-model.yml after a successful rollback."
    )
    assert "cd-model.yml" in str(dispatch_step.get("with", {}).get("script") or "")


def test_cd_model_workflow_scoring_shell_is_syntactically_valid() -> None:
    wf = _load_workflow("cd-model.yml")
    steps = wf["jobs"]["batch-score-and-publish"]["steps"]
    score_step = next(
        s for s in steps if "banking_fti.inference.batch.credit_risk_scorer" in (s.get("run") or "")
    )
    proc = subprocess.run(["bash", "-n"], input=score_step["run"], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr


def test_rollback_workflow_rollback_shell_is_syntactically_valid() -> None:
    wf = _load_workflow("rollback.yml")
    steps = wf["jobs"]["synchronized-rollback"]["steps"]
    rollback_step = next(s for s in steps if "rollback_to_previous" in (s.get("run") or ""))
    proc = subprocess.run(
        ["bash", "-n"], input=rollback_step["run"], text=True, capture_output=True
    )
    assert proc.returncode == 0, proc.stderr


def test_rollback_workflow_confirms_cd_model_recovery() -> None:
    wf = _load_workflow("rollback.yml")
    steps = wf["jobs"]["synchronized-rollback"]["steps"]
    confirm_step = next(s for s in steps if "run" in s and "gh run watch" in (s.get("run") or ""))
    assert confirm_step is not None, (
        "rollback.yml must confirm the cd-model.yml GitHub Pages recovery after dispatch."
    )
    proc = subprocess.run(["bash", "-n"], input=confirm_step["run"], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert "gh run watch" in confirm_step["run"]
