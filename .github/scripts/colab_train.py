"""Bootstrap ct-train dependencies and run the training pipeline on a Colab VM."""

from __future__ import annotations

import json
import os
import subprocess
import sys

REPO = "/content/repo"


def run(cmd: str, env: dict[str, str]) -> None:
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, executable="/bin/bash", env=env)
    if proc.returncode:
        raise SystemExit(proc.returncode)


def main() -> int:
    env = os.environ.copy()
    env["UV_PYTHON"] = "3.12"
    env["MPLBACKEND"] = "Agg"

    run("rm -rf /content/repo && mkdir -p /content/repo", env)
    run("tar -xzf /content/colab_repo.tar.gz -C /content/repo", env)
    run("cd /content/repo && pip install -q uv", env)
    run("cd /content/repo && UV_PYTHON=3.12 uv sync --frozen --extra feature --extra train", env)

    parquet = f"{REPO}/feature_repo/data/credit_applications.parquet"
    if not os.path.exists(parquet):
        run("cd /content/repo && UV_PYTHON=3.12 uv run feast -c feature_repo apply", env)
        run(
            "cd /content/repo && UV_PYTHON=3.12 uv run python -m banking_fti.features.pipeline "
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
        f"colab-{session}",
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
    with open(f"{REPO}/train_result.json", "w", encoding="utf-8") as fh:
        proc = subprocess.run(train, cwd=REPO, env=env, stdout=fh, stderr=sys.stderr)
    with open(f"{REPO}/train_result.json", encoding="utf-8") as fh:
        print(fh.read(), flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
