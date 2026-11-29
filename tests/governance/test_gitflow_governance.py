"""Tests for Banking GitFlow governance, Conventional Branch/Commits, SemVer, and PR promotion."""

import json
from pathlib import Path

import pytest
import yaml

from banking_fti.governance.gitflow import (
    OpenPullRequest,
    SemVer,
    derive_next_semver,
    extract_release_version_from_commit,
    parse_conventional_commit,
    plan_develop_to_release_pr,
    plan_feature_to_develop_pr,
    plan_main_to_develop_pr,
    plan_release_to_main_pr,
    validate_branch_name,
    validate_commit_messages,
)


@pytest.mark.parametrize(
    "branch",
    [
        "feature/gitflow-workflow-governance",
        "feature/01-causal-feature-pipeline",
        "feature/fix-drift-cooldown",
    ],
)
def test_validate_branch_name_accepts_valid_feature_branches(branch: str) -> None:
    result = validate_branch_name(branch)

    assert result.valid is True
    assert result.branch == branch
    assert result.branch_type == "feature"
    assert result.reason == "ok"


@pytest.mark.parametrize(
    "branch",
    [
        "develop",
        "main",
        "release/v0.1.0",
        "bugfix/login-error",
        "fix/header-bug",
        "chore/update-deps",
        "hotfix/urgent-fix",
        "docs/readme",
        "feature/UpperCase",
        "feature/snake_case",
        "feature/-leading-hyphen",
        "feature/trailing-hyphen-",
        "feature/double--hyphen",
        "feature/with.dot",
        "feature/",
        "",
    ],
)
def test_validate_branch_name_rejects_disallowed_local_branches(branch: str) -> None:
    result = validate_branch_name(branch)

    assert result.valid is False
    assert result.reason != ""


def test_validate_branch_name_respects_allow_release_and_allow_protected_flags() -> None:
    release_ok = validate_branch_name("release/v1.2.0", allow_release=True)
    assert release_ok.valid is True
    assert release_ok.branch_type == "release"

    release_bad = validate_branch_name("release/v01.2.0", allow_release=True)
    assert release_bad.valid is False

    develop_ok = validate_branch_name("develop", allow_protected=True)
    assert develop_ok.valid is True
    assert develop_ok.branch_type == "protected"

    main_ok = validate_branch_name("main", allow_protected=True)
    assert main_ok.valid is True
    assert main_ok.branch_type == "protected"


def test_parse_conventional_commit_parses_standard_body_and_footers() -> None:
    msg = (
        "feat(feature-store)!: enforce causal rolling window checks\n"
        "\n"
        "Ensure t+1 events never leak into t aggregations.\n"
        "\n"
        "BREAKING CHANGE: removed legacy window_mode argument\n"
        "Refs: #12"
    )
    parsed = parse_conventional_commit(msg)

    assert parsed.commit_type == "feat"
    assert parsed.scope == "feature-store"
    assert parsed.description == "enforce causal rolling window checks"
    assert parsed.breaking is True
    assert parsed.body == "Ensure t+1 events never leak into t aggregations."
    assert parsed.footers == {
        "BREAKING CHANGE": "removed legacy window_mode argument",
        "Refs": "#12",
    }


def test_parse_conventional_commit_detects_breaking_footer_without_bang() -> None:
    msg = "refactor(api): normalize prediction payload\n\nBREAKING CHANGE: renamed field"
    parsed = parse_conventional_commit(msg)

    assert parsed.commit_type == "refactor"
    assert parsed.breaking is True


@pytest.mark.parametrize(
    "bad_message",
    [
        "",
        "update readme",
        "unknown: add something",
        "feat:missing space after colon",
        "feat: Uppercase description",
        "feat: trailing period.",
        "feat(): empty scope",
        "feat(bad scope): spaces in scope",
        "feat: missing blank line\nbody starts immediately",
    ],
)
def test_parse_conventional_commit_rejects_non_conforming_messages(bad_message: str) -> None:
    with pytest.raises(ValueError):
        parse_conventional_commit(bad_message)


def test_parse_conventional_commit_accepts_headers_longer_than_72_chars() -> None:
    long_msg = (
        "fix(gitflow): derive released baseline from main history and prune merged release branches"
    )
    parsed = parse_conventional_commit(long_msg)
    assert parsed.commit_type == "fix"
    assert parsed.scope == "gitflow"

    plan = plan_feature_to_develop_pr(
        feature_branch="feature/01-causal-feature-pipeline",
        commit_messages=[long_msg],
        open_prs=[],
    )
    assert len(plan.title) <= 72


def test_validate_commit_messages_skips_git_merge_commits_when_enabled() -> None:
    commits = validate_commit_messages(
        [
            "Merge pull request #7 from org/feature/01-init",
            "Merge branch 'develop' into release/v0.1.0",
            "Merge c9920ee78b49bd69ae175edbb98cb3ba9e756461 "
            "into bf3af2c0ad1183842597310f67936f4c94420ed5",
            "fix(ci): handle empty commit diff",
        ],
        ignore_merges=True,
    )

    assert len(commits) == 1
    assert commits[0].commit_type == "fix"


def test_derive_next_semver_starts_at_initial_version_when_no_tag_exists() -> None:
    version = derive_next_semver(None, ["feat(gitflow): bootstrap governance"])

    assert version == SemVer(0, 1, 0)
    assert version.format() == "v0.1.0"


@pytest.mark.parametrize(
    ("latest_tag", "commits", "expected"),
    [
        ("v0.1.0", ["fix(ci): handle empty diff"], "v0.1.1"),
        ("v0.1.0", ["chore(deps): bump ruff"], "v0.1.1"),
        ("v0.1.2", ["feat(batch): add credit scorer"], "v0.2.0"),
        ("v0.2.0", ["feat(api)!: change response schema"], "v0.3.0"),
        ("v1.2.3", ["fix(api): guard NaN input"], "v1.2.4"),
        ("v1.2.3", ["feat(fraud): add amount slices"], "v1.3.0"),
        ("v1.2.3", ["feat(api)!: break payload"], "v2.0.0"),
        ("v1.2.3", ["chore(core): drop legacy field\n\nBREAKING CHANGE: removed x"], "v2.0.0"),
    ],
)
def test_derive_next_semver_applies_semver_rules_from_conventional_commits(
    latest_tag: str,
    commits: list[str],
    expected: str,
) -> None:
    version = derive_next_semver(latest_tag, commits)
    assert version.format() == expected


def test_derive_next_semver_rejects_empty_non_merge_commit_list() -> None:
    with pytest.raises(ValueError, match="no non-merge commits"):
        derive_next_semver("v0.1.0", ["Merge pull request #1 from org/feature/a"])


def test_plan_feature_to_develop_pr_is_idempotent_and_never_enables_automerge() -> None:
    created = plan_feature_to_develop_pr(
        feature_branch="feature/01-causal-pipeline",
        commit_messages=["feat(features): add causal rolling aggregations"],
        open_prs=[],
    )
    assert created.action == "create"
    assert created.head == "feature/01-causal-pipeline"
    assert created.base == "develop"
    assert created.title == "feat(features): add causal rolling aggregations"
    assert created.auto_merge is False
    assert parse_conventional_commit(created.title).commit_type == "feat"

    unchanged = plan_feature_to_develop_pr(
        feature_branch="feature/01-causal-pipeline",
        commit_messages=["feat(features): add causal rolling aggregations"],
        open_prs=[
            OpenPullRequest(
                number=11,
                head="feature/01-causal-pipeline",
                base="develop",
                title=created.title,
                body=created.body,
            )
        ],
    )
    assert unchanged.action == "noop"
    assert unchanged.existing_pr_number == 11
    assert unchanged.auto_merge is False

    updated = plan_feature_to_develop_pr(
        feature_branch="feature/01-causal-pipeline",
        commit_messages=[
            "feat(features): add causal rolling aggregations",
            "test(features): prove no future leakage",
        ],
        open_prs=[
            OpenPullRequest(
                number=11,
                head="feature/01-causal-pipeline",
                base="develop",
                title="feat(features): old title",
                body="old body",
            )
        ],
    )
    assert updated.action == "update"
    assert updated.existing_pr_number == 11
    assert updated.title == "feat: merge feature 01-causal-pipeline into develop"
    assert updated.auto_merge is False


def test_plan_develop_to_release_pr_creates_release_from_main_or_reuses_open_release() -> None:
    no_diff = plan_develop_to_release_pr(
        latest_main_tag="v0.1.0",
        commits_since_main=[],
        existing_release_branches=[],
        open_prs=[],
    )
    assert no_diff.action == "noop"

    fresh = plan_develop_to_release_pr(
        latest_main_tag=None,
        commits_since_main=["feat(gitflow): bootstrap governance"],
        existing_release_branches=[],
        open_prs=[],
    )
    assert fresh.action == "create"
    assert fresh.head == "develop"
    assert fresh.base == "release/v0.1.0"
    assert fresh.create_base_from_ref == "main"
    assert fresh.title == "chore(release): prepare release v0.1.0"
    assert fresh.auto_merge is False

    reused = plan_develop_to_release_pr(
        latest_main_tag="v0.1.0",
        commits_since_main=["feat(batch): add scorer", "fix(ci): fix check"],
        existing_release_branches=["release/v0.2.0"],
        open_prs=[],
    )
    assert reused.action == "create"
    assert reused.base == "release/v0.2.0"
    assert reused.create_base_from_ref is None
    assert reused.auto_merge is False


def test_plan_release_to_main_pr_validates_branch_and_is_idempotent() -> None:
    with pytest.raises(ValueError, match="release"):
        plan_release_to_main_pr("develop", open_prs=[])

    created = plan_release_to_main_pr("release/v0.2.0", open_prs=[])
    assert created.action == "create"
    assert created.head == "release/v0.2.0"
    assert created.base == "main"
    assert created.title == "chore(release): release v0.2.0"
    assert created.auto_merge is False

    unchanged = plan_release_to_main_pr(
        "release/v0.2.0",
        open_prs=[
            OpenPullRequest(
                number=24,
                head="release/v0.2.0",
                base="main",
                title=created.title,
                body=created.body,
            )
        ],
    )
    assert unchanged.action == "noop"
    assert unchanged.existing_pr_number == 24


def test_cli_validate_branch_and_commits_return_expected_exit_codes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from banking_fti.governance.cli import main

    assert main(["validate-branch", "--branch", "feature/00-gitflow"]) == 0
    assert main(["validate-branch", "--branch", "hotfix/urgent"]) == 1

    assert (
        main(
            [
                "validate-commits",
                "--pr-title",
                "feat(gitflow): add automated pr chain",
                "--message",
                "feat(gitflow): add branch validator",
            ]
        )
        == 0
    )
    assert main(["validate-commits", "--pr-title", "Bad title"]) == 1
    captured = capsys.readouterr()
    assert "Bad title" in captured.err


def test_cli_plan_promotion_outputs_json_action(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from banking_fti.governance.cli import main

    exit_code = main(
        [
            "plan-promotion",
            "--stage",
            "develop-to-release",
            "--latest-tag",
            "v0.1.0",
            "--message",
            "feat(batch): add portfolio scorer",
            "--existing-release-branches-json",
            "[]",
            "--open-prs-json",
            "[]",
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "create"
    assert payload["head"] == "develop"
    assert payload["base"] == "release/v0.2.0"
    assert payload["create_base_from_ref"] == "main"
    assert payload["auto_merge"] is False


def test_plan_develop_to_release_pr_ignores_stale_released_branches() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.1.0",
        commits_since_main=["feat(batch): add portfolio scorer"],
        existing_release_branches=["release/v0.1.0"],
        open_prs=[],
    )

    assert plan.action == "create"
    assert plan.base == "release/v0.2.0"
    assert plan.create_base_from_ref == "main"


def test_cli_plan_promotion_parses_github_rest_api_pr_payload(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from banking_fti.governance.cli import main

    github_prs = json.dumps(
        [
            {
                "number": 42,
                "head": {"ref": "feature/01-init"},
                "base": {"ref": "develop"},
                "title": "feat(features): old title",
                "body": None,
            }
        ]
    )
    exit_code = main(
        [
            "plan-promotion",
            "--stage",
            "feature-to-develop",
            "--feature-branch",
            "feature/01-init",
            "--message",
            "feat(features): add causal pipeline",
            "--open-prs-json",
            github_prs,
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "update"
    assert payload["existing_pr_number"] == 42
    assert payload["auto_merge"] is False


def test_parse_conventional_commit_rejects_non_ascii_header() -> None:
    with pytest.raises(ValueError, match="ASCII"):
        parse_conventional_commit("feat(api): adicionar validação de fraude")


def test_plan_feature_to_develop_pr_returns_noop_when_no_commits_ahead() -> None:
    action = plan_feature_to_develop_pr(
        feature_branch="feature/01-empty",
        commit_messages=[],
        open_prs=[],
    )

    assert action.action == "noop"
    assert action.auto_merge is False


def test_plan_main_to_develop_pr_and_cli_backmerge(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from banking_fti.governance.cli import main

    noop_plan = plan_main_to_develop_pr(commits_ahead=[], open_prs=[])
    assert noop_plan.action == "noop"
    assert noop_plan.auto_merge is False

    create_plan = plan_main_to_develop_pr(
        commits_ahead=["chore(release): release v0.3.0"],
        open_prs=[],
    )
    assert create_plan.action == "create"
    assert create_plan.head == "main"
    assert create_plan.base == "develop"
    assert create_plan.title == "chore(gitflow): back-merge main into develop"
    assert create_plan.auto_merge is False

    existing_pr = OpenPullRequest(
        number=42,
        head="main",
        base="develop",
        title=create_plan.title,
        body=create_plan.body,
    )
    idempotent_plan = plan_main_to_develop_pr(
        commits_ahead=["chore(release): release v0.3.0"],
        open_prs=[existing_pr],
    )
    assert idempotent_plan.action == "noop"

    capsys.readouterr()
    exit_code = main(
        [
            "plan-promotion",
            "--stage",
            "main-to-develop",
            "--message",
            "chore(release): release v0.3.0",
            "--open-prs-json",
            "[]",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "create"
    assert payload["head"] == "main"
    assert payload["base"] == "develop"


def test_plan_main_to_develop_pr_noop_when_only_merge_commits() -> None:
    plan = plan_main_to_develop_pr(
        commits_ahead=[
            "Merge pull request #34 from lis-r-barreto/develop",
            "Merge branch 'develop' into feature/06b-lean-3-container-fti",
            "Merge remote-tracking branch 'origin/main'",
        ],
        open_prs=[],
    )

    assert plan.action == "noop"
    assert plan.auto_merge is False
    assert "release-only" in plan.body


def test_plan_develop_to_release_pr_returns_noop_when_no_commits_ahead_of_open_release() -> None:
    action = plan_develop_to_release_pr(
        latest_main_tag=None,
        commits_since_main=["feat(gitflow): bootstrap governance"],
        existing_release_branches=["release/v0.1.0"],
        open_prs=[],
        commits_since_release=[],
    )

    assert action.action == "noop"
    assert action.auto_merge is False


def test_plan_develop_to_release_pr_bumps_past_merged_release_branches_even_without_tag() -> None:
    feat_plan = plan_develop_to_release_pr(
        latest_main_tag="v0.1.0",
        commits_since_main=["feat(training): add validation notebook"],
        existing_release_branches=["release/v0.1.0", "release/v0.2.0"],
        merged_release_branches=["release/v0.1.0", "release/v0.2.0"],
        open_prs=[],
    )
    assert feat_plan.action == "create"
    assert feat_plan.base == "release/v0.3.0"
    assert feat_plan.title == "chore(release): prepare release v0.3.0"
    assert feat_plan.create_base_from_ref == "main"

    fix_plan = plan_develop_to_release_pr(
        latest_main_tag="v0.1.0",
        commits_since_main=["fix(ci): handle missing tag"],
        existing_release_branches=["release/v0.1.0", "release/v0.2.0"],
        merged_release_branches=["release/v0.2.0"],
        open_prs=[],
    )
    assert fix_plan.action == "create"
    assert fix_plan.base == "release/v0.2.1"
    assert fix_plan.title == "chore(release): prepare release v0.2.1"
    assert fix_plan.create_base_from_ref == "main"


def test_extract_release_version_from_commit() -> None:
    github_merge = (
        "Merge pull request #9 from lis-r-barreto/release/v0.2.0\n\nchore(release): release v0.2.0"
    )
    assert extract_release_version_from_commit(github_merge) == "v0.2.0"
    assert extract_release_version_from_commit("chore(release): release v1.2.3") == "v1.2.3"
    assert extract_release_version_from_commit("feat(mlflow): add adapter") is None


def test_cli_plan_promotion_and_resolve_release_tag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from banking_fti.governance.cli import main

    exit_code = main(
        [
            "plan-promotion",
            "--stage",
            "develop-to-release",
            "--latest-tag",
            "v0.1.0",
            "--message",
            "feat(mlflow): add mlflow registry",
            "--existing-release-branches-json",
            '["release/v0.1.0", "release/v0.2.0"]',
            "--merged-release-branches-json",
            '["release/v0.1.0", "release/v0.2.0"]',
            "--open-prs-json",
            "[]",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "create"
    assert payload["base"] == "release/v0.3.0"
    assert payload["title"] == "chore(release): prepare release v0.3.0"

    assert (
        main(
            [
                "resolve-release-tag",
                "--message",
                "Merge pull request #9 from org/release/v0.2.0",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == "v0.2.0"

    assert main(["resolve-release-tag", "--message", "feat(mlflow): add adapter"]) == 0
    assert capsys.readouterr().out.strip() == ""


def test_cd_pipeline_workflow_tags_main_releases_and_excludes_merged_release_branches() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "cd-pipeline.yml").read_text(encoding="utf-8")
    )
    push_branches = workflow[True]["push"]["branches"]
    assert "main" in push_branches

    jobs = workflow["jobs"]
    open_release_steps = "\n".join(
        str(step.get("with", {}).get("script", "")) for step in jobs["open-release-pr"]["steps"]
    )
    assert "--merged-release-branches-json" in open_release_steps
    assert "--main-commit-range" in open_release_steps
    assert '"branch", "-r", "--merged", "origin/main"' in open_release_steps

    assert "tag-release" in jobs
    tag_job = jobs["tag-release"]
    assert tag_job["if"] == "github.ref == 'refs/heads/main'"
    assert tag_job["permissions"]["contents"] == "write"
    tag_steps_text = "\n".join(
        str(step.get("run", "")) + "\n" + str(step.get("with", {}).get("script", ""))
        for step in tag_job["steps"]
    )
    assert "resolve-release-tag" in tag_steps_text
    assert "refs/tags/" in tag_steps_text
    assert "deleteRef" not in tag_steps_text


def test_plan_develop_to_release_pr_bumps_past_released_main_commits_when_branch_deleted() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.1.0",
        commits_since_main=["feat(training): add validation notebook"],
        existing_release_branches=[],
        merged_release_branches=[],
        main_commit_messages=[
            "Merge pull request #9 from lis-r-barreto/release/v0.2.0\n\n"
            "chore(release): release v0.2.0"
        ],
        open_prs=[],
    )

    assert plan.action == "create"
    assert plan.base == "release/v0.3.0"
    assert plan.title == "chore(release): prepare release v0.3.0"
    assert plan.create_base_from_ref == "main"


def test_plan_develop_to_release_pr_reuses_release_branch_with_open_promotion_pr() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.3.0",
        commits_since_main=[
            "fix(notebook): resolve project root when running from notebooks dir",
            "fix(notebook): reapply project root resolution in cell 1",
        ],
        existing_release_branches=["release/v0.1.0", "release/v0.2.0", "release/v0.3.1"],
        merged_release_branches=["release/v0.1.0", "release/v0.2.0", "release/v0.3.1"],
        commits_since_release=["fix(notebook): reapply project root resolution in cell 1"],
        open_prs=[
            OpenPullRequest(
                number=39,
                head="develop",
                base="release/v0.3.1",
                title="chore(release): prepare release v0.3.1",
                body="",
            )
        ],
    )

    assert plan.action == "update"
    assert plan.head == "develop"
    assert plan.base == "release/v0.3.1"
    assert plan.create_base_from_ref is None
    assert plan.auto_merge is False


def test_plan_develop_to_release_pr_treats_merged_branch_without_open_pr_as_released() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.3.0",
        commits_since_main=["fix(notebook): resolve project root when running from notebooks dir"],
        existing_release_branches=["release/v0.3.1"],
        merged_release_branches=["release/v0.3.1"],
        open_prs=[],
    )

    assert plan.action == "create"
    assert plan.base == "release/v0.3.2"
    assert plan.create_base_from_ref == "main"


def test_plan_develop_to_release_pr_noop_for_active_release_without_new_commits() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.3.0",
        commits_since_main=["fix(notebook): resolve project root when running from notebooks dir"],
        existing_release_branches=["release/v0.3.1"],
        merged_release_branches=["release/v0.3.1"],
        commits_since_release=[],
        open_prs=[
            OpenPullRequest(
                number=39,
                head="develop",
                base="release/v0.3.1",
                title="chore(release): prepare release v0.3.1",
                body="",
            )
        ],
    )

    assert plan.action == "noop"
    assert plan.base == "release/v0.3.1"
    assert plan.auto_merge is False


def test_cli_plan_promotion_reuses_release_branch_with_open_promotion_pr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from banking_fti.governance.cli import main

    open_prs = json.dumps(
        [
            {
                "number": 39,
                "head": {"ref": "develop"},
                "base": {"ref": "release/v0.3.1"},
                "title": "chore(release): prepare release v0.3.1",
                "body": None,
            }
        ]
    )
    exit_code = main(
        [
            "plan-promotion",
            "--stage",
            "develop-to-release",
            "--latest-tag",
            "v0.3.0",
            "--message",
            "fix(notebook): reapply project root resolution in cell 1",
            "--existing-release-branches-json",
            '["release/v0.1.0", "release/v0.2.0", "release/v0.3.1"]',
            "--merged-release-branches-json",
            '["release/v0.1.0", "release/v0.2.0", "release/v0.3.1"]',
            "--open-prs-json",
            open_prs,
        ]
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["base"] == "release/v0.3.1"
    assert payload["create_base_from_ref"] is None
    assert payload["auto_merge"] is False


def _open_release_pr_script() -> str:
    """Return the github-script body for the open-release-pr job."""
    repo_root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "cd-pipeline.yml").read_text(encoding="utf-8")
    )
    script = ""
    for step in workflow["jobs"]["open-release-pr"]["steps"]:
        with_ = step.get("with") or {}
        if isinstance(with_.get("script"), str):
            script = with_["script"]
    return script


def test_cd_pipeline_open_release_pr_logs_plan_before_actions() -> None:
    script = _open_release_pr_script()
    assert "core.info(" in script
    log_marker = "`Promotion plan: ${JSON.stringify("
    assert log_marker in script
    assert script.index(log_marker) < script.index("createRef(")
    assert script.index(log_marker) < script.index("pulls.create(")
    assert script.index(log_marker) < script.index("pulls.update(")


def test_cd_pipeline_create_ref_only_swallows_existing_reference() -> None:
    script = _open_release_pr_script()
    assert "reference already exists" in script
    assert "throw err" in script
    assert "core.error(" in script
    assert "err.status !== 422" not in script


def test_cd_pipeline_verifies_base_branch_exists_before_pull_request() -> None:
    script = _open_release_pr_script()
    assert "ref: `heads/${plan.base}`" in script
    assert "does not exist" in script
    assert "err.status !== 404" in script
    assert script.index("ref: `heads/${plan.base}`") < script.index("pulls.create(")
    assert script.index("ref: `heads/${plan.base}`") < script.index("pulls.update(")


def test_cd_pipeline_pull_request_creation_keeps_auto_merge_disabled() -> None:
    script = _open_release_pr_script()
    assert "pulls.create({" in script
    assert "pulls.update({" in script
    assert "auto_merge" not in script


def test_plan_develop_to_release_pr_ignores_release_commit_on_main_for_open_promotion_pr() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.3.0",
        commits_since_main=["fix(notebook): resolve project root when running from notebooks dir"],
        existing_release_branches=["release/v0.3.1"],
        merged_release_branches=["release/v0.3.1"],
        commits_since_release=["fix(notebook): reapply project root resolution in cell 1"],
        main_commit_messages=[
            "Merge pull request #38 from lis-r-barreto/release/v0.3.1\n\n"
            "chore(release): release v0.3.1"
        ],
        open_prs=[
            OpenPullRequest(
                number=39,
                head="develop",
                base="release/v0.3.1",
                title="chore(release): prepare release v0.3.1",
                body="",
            )
        ],
    )

    assert plan.base == "release/v0.3.1"
    assert plan.create_base_from_ref is None
    assert plan.auto_merge is False


def test_plan_develop_to_release_pr_excludes_release_at_or_below_released_version() -> None:
    plan = plan_develop_to_release_pr(
        latest_main_tag="v0.3.0",
        commits_since_main=["fix(governance): keep release planner aligned"],
        existing_release_branches=["release/v0.2.0"],
        merged_release_branches=[],
        open_prs=[],
    )

    assert plan.action == "create"
    assert plan.base == "release/v0.3.1"
    assert plan.create_base_from_ref == "main"


def test_ci_workflow_least_privilege_and_decoupled_pr_lint() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((repo_root / ".github" / "workflows" / "ci.yml").read_text("utf-8"))

    triggers = workflow[True]
    assert "schedule" not in triggers
    assert triggers["push"]["branches"] == ["feature/**"]
    assert triggers["pull_request"]["branches"] == ["develop"]
    assert workflow.get("permissions") == {"contents": "read"}

    jobs = workflow["jobs"]
    assert jobs["governance-and-quality"]["permissions"] == {"contents": "read"}
    assert jobs["open-develop-pr"]["permissions"] == {
        "contents": "read",
        "pull-requests": "write",
    }

    assert "pr-commit-lint" in jobs
    pr_lint = jobs["pr-commit-lint"]
    assert pr_lint["if"] == "github.event_name == 'pull_request'"
    assert pr_lint["permissions"] == {"contents": "read"}
    pr_lint_text = "\n".join(str(step.get("run", "")) for step in pr_lint["steps"])
    assert "validate-commits" in pr_lint_text
    assert "--pr-title" in pr_lint_text

    open_pr_text = "\n".join(
        str(step.get("run", "")) + "\n" + str(step.get("with", {}).get("script", ""))
        for step in jobs["open-develop-pr"]["steps"]
    )
    assert "validate-commits" not in open_pr_text


def test_cd_pipeline_workflow_mlops_level2_environments_and_artifact_progression() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "cd-pipeline.yml").read_text("utf-8")
    )

    triggers = workflow[True]
    assert "schedule" not in triggers
    assert workflow.get("permissions") == {"contents": "read"}

    jobs = workflow["jobs"]

    dev_job = jobs["dev-validate"]
    assert dev_job["environment"] == "dev"
    assert dev_job["permissions"] == {"contents": "read", "packages": "write"}
    dev_text = "\n".join(str(step.get("run", "")) for step in dev_job["steps"])
    assert "make check" not in dev_text
    assert "docker compose" in dev_text
    assert "serve-batch" in dev_text

    hom_job = jobs["hom-validate"]
    assert hom_job["environment"] == "hom"
    assert hom_job["permissions"] == {"contents": "read", "packages": "write"}
    hom_text = "\n".join(str(step.get("run", "")) for step in hom_job["steps"])
    assert "make check" not in hom_text
    assert "imagetools create" in hom_text
    assert "rc-" in hom_text
    assert "@challenger" in hom_text

    tag_job = jobs["tag-release"]
    assert tag_job["environment"] == "prd"
    assert tag_job["permissions"] == {"contents": "write", "packages": "write"}
    tag_text = "\n".join(
        str(step.get("run", "")) + "\n" + str(step.get("with", {}).get("script", ""))
        for step in tag_job["steps"]
    )
    assert "imagetools create" in tag_text
    assert "createRelease" in tag_text
    assert "feast" in tag_text

    backmerge_job = jobs["open-backmerge-pr"]
    assert backmerge_job["permissions"] == {"contents": "read", "pull-requests": "write"}
    backmerge_text = "\n".join(
        str(step.get("with", {}).get("script", "")) for step in backmerge_job["steps"]
    )
    assert "main-to-develop" in backmerge_text

    open_release_job = jobs["open-release-pr"]
    assert open_release_job["permissions"]["actions"] == "write"
    open_release_text = "\n".join(
        str(step.get("with", {}).get("script", "")) for step in open_release_job["steps"]
    )
    assert "repos.merge" in open_release_text
    assert "createWorkflowDispatch" in open_release_text


def test_plan_feature_to_develop_pr_does_not_abort_on_historical_non_conventional_commits() -> None:
    plan = plan_feature_to_develop_pr(
        feature_branch="feature/05b-06-cicd-hardening",
        commit_messages=[
            "WIP checkpoint without conventional header",
            "feat(ci): harden workflows",
        ],
        open_prs=[],
    )
    assert plan.action == "create"
    assert plan.title == "feat: merge feature 05b-06-cicd-hardening into develop"
    assert plan.auto_merge is False
