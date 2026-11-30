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
    assert "capture_output=True" in script
    assert "stderr=sys.stderr" not in script
    assert "extract_result" in script
    assert "splitlines" in script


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
    assert "normalize_train_result.py train_output.log train_result.json" in run_script
    assert "> train_result.json" not in run_script
    assert 'exit "$TRAIN_EXIT"' in run_script


def test_normalize_train_result_extracts_json_from_banner_output(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "normalize_train_result.py"
    assert script.exists()
    log = tmp_path / "train.log"
    destination = tmp_path / "train_result.json"
    log.write_text('View run at: https://example\n{"promoted": true}\n', encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(log), str(destination)],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(destination.read_text(encoding="utf-8")) == {"promoted": True}


def test_normalize_train_result_falls_back_to_raw_output(tmp_path: Path) -> None:
    script = _REPO_ROOT / ".github" / "scripts" / "normalize_train_result.py"
    log = tmp_path / "train.log"
    destination = tmp_path / "train_result.json"
    log.write_text("training failed without a result", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), str(log), str(destination)],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert destination.read_text(encoding="utf-8") == "training failed without a result"


def test_normalize_train_result_matches_colab_runner_extraction() -> None:
    import importlib.util

    def _load_module(name: str, path: Path) -> Any:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    colab_path = _REPO_ROOT / ".github" / "scripts" / "colab_train.py"
    colab = _load_module("colab_train_runner", colab_path)
    normalizer = _load_module(
        "normalize_train_result", _REPO_ROOT / ".github" / "scripts" / "normalize_train_result.py"
    )
    fixtures = [
        'View run x at: https://example\nView experiment at: https://example\n{"ok": true}\n',
        "no json here",
        '{"not": "closed"\n{"ok": true}',
    ]
    for output in fixtures:
        assert normalizer.extract_result(output) == colab.extract_result(output)


def test_fp_ingest_skips_dispatch_when_dvc_push_was_skipped() -> None:
    raw = (_REPO_ROOT / ".github" / "workflows" / "fp-ingest.yml").read_text(encoding="utf-8")
    assert "if (!dvcPushed)" in raw
    assert "DVC push was skipped" in raw


def test_colab_runner_extracts_json_from_mlflow_banner_output() -> None:
    import importlib.util

    path = _REPO_ROOT / ".github" / "scripts" / "colab_train.py"
    spec = importlib.util.spec_from_file_location("colab_train_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = 'View run x at: https://example\nView experiment at: https://example\n{"ok": true}\n'
    assert module.extract_result(output) == '{"ok": true}'
    assert module.extract_result("no json here") == "no json here"
