"""Tier 3 contract tests for the simplified CI/CD posture.

GitHub Actions is a quality gate plus a non-deploying GitFlow PR promotion chain.
Training, retraining, model promotion, deployment and rollback belong to the local
stack, not to an active workflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _REPO_ROOT / ".github" / "workflows"
_SCRIPTS = _REPO_ROOT / ".github" / "scripts"

_ACTIVE_WORKFLOWS = {"ci.yml", "pr-promotion.yml"}
_REMOVED_WORKFLOWS = {
    "cd-pipeline.yml",
    "cd-model.yml",
    "ct-train.yml",
    "fp-ingest.yml",
    "promotion.yml",
    "rollback.yml",
}
_REMOVED_SCRIPTS = {
    "colab_train.py",
    "restore_dvc_lock.py",
    "tag_release.cjs",
    "write_dvc_credentials.py",
}
_FORBIDDEN_WORKFLOW_TOKENS = (
    "secrets.",
    "gh_dispatch_token",
    "google-colab-cli",
    "colab_token_json",
    "dagshub",
    "mlflow_tracking_uri",
    "neon",
    "render",
    "docker/build-push-action",
    "ghcr.io",
    "dvc push",
    "dvc pull",
    "feast apply",
    "createdispatchevent",
    "model_promoted",
    "credit_risk_scorer",
    "training.pipeline",
    "rollback_to_previous",
    "actions/deploy-pages",
    "pages: write",
    "packages: write",
    "createrelease",
    "refs/tags/",
)


def _load_workflow(name: str) -> dict[Any, Any]:
    path = _WORKFLOWS / name
    assert path.exists(), f"Missing workflow file: {path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _workflow_on(data: dict[Any, Any]) -> dict[str, Any]:
    # PyYAML parses unquoted `on:` as boolean True under YAML 1.1
    on_block = data.get("on") if "on" in data else data.get(True)
    assert isinstance(on_block, dict)
    return on_block


def test_only_quality_gate_and_promotion_workflows_are_active() -> None:
    actual = {path.name for path in _WORKFLOWS.iterdir() if path.suffix in {".yml", ".yaml"}}
    assert actual == _ACTIVE_WORKFLOWS


def test_obsolete_cloud_workflows_and_scripts_are_removed() -> None:
    for name in _REMOVED_WORKFLOWS:
        assert not (_WORKFLOWS / name).exists(), f"Obsolete workflow still present: {name}"
    for name in _REMOVED_SCRIPTS:
        assert not (_SCRIPTS / name).exists(), f"Obsolete cloud script still present: {name}"


def test_active_workflows_do_not_train_deploy_or_rollback() -> None:
    for name in sorted(_ACTIVE_WORKFLOWS):
        raw = (_WORKFLOWS / name).read_text(encoding="utf-8").lower()
        for token in _FORBIDDEN_WORKFLOW_TOKENS:
            assert token not in raw, f"{name} contains forbidden token {token!r}"


def test_local_composite_action_is_preceded_by_checkout() -> None:
    for name in sorted(_ACTIVE_WORKFLOWS):
        workflow = _load_workflow(name)
        for job_name, job in workflow["jobs"].items():
            uses_list = [str(step.get("uses", "")) for step in job["steps"]]
            if any(u.startswith("./.github/actions/") for u in uses_list):
                checkout_idx = next(
                    (i for i, u in enumerate(uses_list) if u.startswith("actions/checkout@")),
                    None,
                )
                local_idx = next(
                    i for i, u in enumerate(uses_list) if u.startswith("./.github/actions/")
                )
                assert checkout_idx is not None and checkout_idx < local_idx, (
                    f"{name}:{job_name} must run actions/checkout before local composite action"
                )


def test_ci_workflow_is_the_quality_gate() -> None:
    workflow = _load_workflow("ci.yml")
    on_block = _workflow_on(workflow)

    assert set(on_block["push"]["branches"]) == {
        "feature/**",
        "develop",
        "release/v*",
        "main",
    }
    assert on_block["pull_request"]["branches"] == ["develop", "release/v*", "main"]
    assert "schedule" not in on_block
    assert (
        workflow["jobs"]["governance-and-quality"]["if"]
        == "github.event_name != 'pull_request' || github.event.pull_request.head.repo.fork"
    )

    raw = (_WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "Run quality checks and offline pytest" in raw
    assert "make check" in raw


def test_promotion_workflow_has_only_non_deploying_pr_jobs() -> None:
    workflow = _load_workflow("pr-promotion.yml")
    on_block = _workflow_on(workflow)

    assert set(on_block["push"]["branches"]) == {"develop", "release/v*", "main"}
    assert "schedule" not in on_block

    jobs = workflow["jobs"]
    assert set(jobs) == {"develop-to-release", "release-to-main", "main-to-develop"}
    for job in jobs.values():
        assert "environment" not in job

    open_release_step = "\n".join(
        str(step.get("with", {}).get("script", "")) for step in jobs["develop-to-release"]["steps"]
    )
    assert "promote_develop_to_release.cjs" in open_release_step

    open_release_script = (_SCRIPTS / "promote_develop_to_release.cjs").read_text(encoding="utf-8")
    assert "--merged-release-branches-json" in open_release_script
    assert "--main-commit-range" in open_release_script
    assert "--release-remote" in open_release_script
    assert '"branch", "-r", "--merged", "origin/main"' in open_release_script
    assert 'workflow_id: "pr-promotion.yml"' in open_release_script
    assert "runPlanPromotion(" in open_release_script
    assert "applyPrPlan(" in open_release_script
    assert "parseSemver" not in open_release_script
    assert "auto_merge" not in open_release_script

    gov_helper = (_SCRIPTS / "governance_cli.cjs").read_text(encoding="utf-8")
    assert "plan-promotion" in gov_helper

    apply_helper = (_SCRIPTS / "apply_pr_plan.cjs").read_text(encoding="utf-8")
    assert "pulls.create(" in apply_helper
    assert "pulls.update(" in apply_helper
    assert "auto_merge" not in apply_helper

    stage_helper = (_SCRIPTS / "promote_stage.cjs").read_text(encoding="utf-8")
    assert "runPlanPromotion(" in stage_helper
    for job_name in ("release-to-main", "main-to-develop"):
        script = "\n".join(
            str(step.get("with", {}).get("script", "")) for step in jobs[job_name]["steps"]
        )
        assert "promote_stage.cjs" in script

    assert jobs["main-to-develop"]["permissions"] == {
        "contents": "read",
        "pull-requests": "write",
    }
