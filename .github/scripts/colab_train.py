"""Bootstrap ct-train dependencies and run the training pipeline on a Colab VM."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO = "/content/repo"
ENV_FILE = "/content/colab_env.json"


def run(cmd: str, env: dict[str, str]) -> None:
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, executable="/bin/bash", env=env)
    if proc.returncode:
        raise SystemExit(proc.returncode)


def load_remote_env(env: dict[str, str]) -> None:
    path = Path(ENV_FILE)
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print("Could not read remote env file; MLflow credentials may be missing.", flush=True)
        return
    if isinstance(data, dict):
        for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
            value = data.get(key)
            if isinstance(value, str) and value:
                env[key] = value
    path.unlink(missing_ok=True)


def main() -> int:
    env = os.environ.copy()
    env["UV_PYTHON"] = "3.12"
    env["MPLBACKEND"] = "Agg"
    load_remote_env(env)

    run(f"rm -rf {REPO} && mkdir -p {REPO}", env)
    run(f"tar -xzf /content/colab_repo.tar.gz -C {REPO}", env)
    run(f"cd {REPO} && pip install -q uv", env)
    run(f"cd {REPO} && UV_PYTHON=3.12 uv sync --frozen --extra feature --extra train", env)

    parquet = f"{REPO}/feature_repo/data/credit_applications.parquet"
    if not os.path.exists(parquet):
        run(f"cd {REPO} && UV_PYTHON=3.12 uv run feast -c feature_repo apply", env)
        run(
            f"cd {REPO} && UV_PYTHON=3.12 uv run python -m banking_fti.features.pipeline "
            "--repo-path feature_repo --data-dir feature_repo/data "
            "--data-source simulator --incremental-batches 1",
            env,
        )

    metadata = json.dumps(
        {
            "cloud_provider": "google_colab",
            "trigger_event": env.get("TRIGGER_EVENT", "unknown"),
            "workflow_run_id": env.get("GITHUB_RUN_ID", "unknown"),
        }
    )
    session = env.get("COLAB_SESSION_NAME", "colab")
    raw_runtime = env.get("COLAB_RUNTIME_ID") or f"colab-{session}"
    runtime_id = next(
        (line.strip() for line in raw_runtime.splitlines() if line.strip()),
        f"colab-{session}",
    )
    train = [
        "uv",
        "run",
        "python",
        "-m",
        "banking_fti.training.pipeline",
        "--repo-path",
        "feature_repo",
        "--data-dir",
        "feature_repo/data",
        "--artifact-dir",
        "artifacts/models",
        "--model",
        env.get("TARGET_MODEL", "credit_risk_batch"),
        "--num-boost-round",
        env.get("NUM_BOOST_ROUND", "100"),
        "--compute-backend",
        "colab_gpu",
        "--executor",
        "google_colab_cli",
        "--colab-gpu-type",
        env.get("COLAB_GPU_TYPE", "T4"),
        "--colab-session-name",
        session,
        "--colab-runtime-id",
        runtime_id,
        "--cloud-metadata-json",
        metadata,
        "--mlflow-tracking-uri",
        env.get("MLFLOW_TRACKING_URI", f"sqlite:///{REPO}/mlflow_ct.db"),
        "--mlflow-experiment",
        "banking_fti",
        "--mlflow-environment",
        env.get("MLFLOW_ENVIRONMENT", "local"),
        "--require-promotion",
    ]
    print("\n$ " + " ".join(train), flush=True)
    result_log = f"{REPO}/train_output.log"
    with Path(result_log).open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            train, cwd=REPO, env=env, text=True, stdout=log_file, stderr=subprocess.STDOUT
        )
    normalizer = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "banking_fti.training.train_result",
            "--log",
            result_log,
            "--out",
            f"{REPO}/train_result.json",
            "--strict",
        ],
        cwd=REPO,
        env=env,
        text=True,
        capture_output=True,
    )
    if normalizer.returncode != 0:
        return normalizer.returncode
    result = Path(f"{REPO}/train_result.json").read_text(encoding="utf-8")
    if result != Path(result_log).read_text(encoding="utf-8"):
        print("Wrote normalized train_result.json (CLI banners stripped).", flush=True)
    Path(result_log).unlink(missing_ok=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
