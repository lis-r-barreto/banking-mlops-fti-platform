"use strict";

const { execFileSync } = require("node:child_process");
const { applyPrPlan } = require("./apply_pr_plan.cjs");
const { fetchOrigin, runPlanPromotion } = require("./governance_cli.cjs");

function resolveLatestMainTag() {
  try {
    const tagsRaw = execFileSync(
      "git",
      ["tag", "--merged", "origin/main", "--list", "v*", "--sort=-v:refname"],
      { encoding: "utf8" },
    );
    return (
      tagsRaw
        .split(/\r?\n/)
        .map((line) => line.trim())
        .find((line) => /^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/.test(line)) || ""
    );
  } catch {
    return "";
  }
}

async function runDevelopToRelease({ github, core, context }) {
  const { owner, repo } = context.repo;

  fetchOrigin(["+refs/heads/*:refs/remotes/origin/*", "--tags"]);
  const latestTag = resolveLatestMainTag();

  const { data: refs } = await github.rest.git.listMatchingRefs({
    owner,
    repo,
    ref: "heads/release/v",
  });
  const existingReleases = refs.map((item) => item.ref.replace("refs/heads/", ""));

  const mergedRaw = execFileSync(
    "git",
    ["branch", "-r", "--merged", "origin/main", "--list", "origin/release/v*"],
    { encoding: "utf8" },
  );
  const mergedReleases = mergedRaw
    .split(/\r?\n/)
    .map((line) => line.trim().replace(/^origin\//, ""))
    .filter(Boolean);

  const { data: openPrs } = await github.rest.pulls.list({
    owner,
    repo,
    state: "open",
    head: `${owner}:develop`,
  });

  const plan = runPlanPromotion(
    "develop-to-release",
    [
      "--latest-tag",
      latestTag,
      "--commit-range",
      "origin/main..HEAD",
      "--main-commit-range",
      "origin/main",
      "--release-remote",
      "origin",
      "--existing-release-branches-json",
      JSON.stringify(existingReleases),
      "--merged-release-branches-json",
      JSON.stringify(mergedReleases),
    ],
    openPrs,
  );

  core.info(
    `Promotion plan: ${JSON.stringify({
      action: plan.action,
      head: plan.head,
      base: plan.base,
      create_base_from_ref: plan.create_base_from_ref,
      existing_pr_number: plan.existing_pr_number,
    })}`,
  );

  if (plan.action === "noop") {
    core.info(plan.body || "No release PR action required.");
    return;
  }

  if (!plan.create_base_from_ref && plan.base && plan.action === "create") {
    try {
      const mergeResp = await github.rest.repos.merge({
        owner,
        repo,
        base: plan.base,
        head: "develop",
        commit_message: `chore(release): merge develop into ${plan.base}`,
      });
      if (mergeResp.status === 201) {
        await github.rest.actions.createWorkflowDispatch({
          owner,
          repo,
          workflow_id: "pr-promotion.yml",
          ref: plan.base,
        });
      }
      core.info(`Accumulated develop into existing ${plan.base}; keeping single release -> main PR.`);
      return;
    } catch (err) {
      if (err.status !== 409) {
        throw err;
      }
      core.warning(`Merge conflict accumulating develop into ${plan.base}; falling back to PR.`);
    }
  }

  if (plan.create_base_from_ref) {
    const { data: mainRef } = await github.rest.git.getRef({
      owner,
      repo,
      ref: `heads/${plan.create_base_from_ref}`,
    });
    try {
      await github.rest.git.createRef({
        owner,
        repo,
        ref: `refs/heads/${plan.base}`,
        sha: mainRef.object.sha,
      });
    } catch (err) {
      const alreadyExists =
        err.status === 422 && /reference already exists/i.test(String(err.message ?? ""));
      if (alreadyExists) {
        core.info(`Release branch ${plan.base} already exists; continuing.`);
      } else {
        core.error(`Failed to create release branch ${plan.base}: ${err.message}`);
        throw err;
      }
    }
  }

  try {
    await github.rest.git.getRef({
      owner,
      repo,
      ref: `heads/${plan.base}`,
    });
  } catch (err) {
    if (err.status !== 404) {
      throw err;
    }
    throw new Error(
      `Promotion PR base branch '${plan.base}' does not exist; cannot open PR from '${plan.head}'.`,
    );
  }

  await applyPrPlan({ github, core, owner, repo, plan });
}

module.exports = { runDevelopToRelease };
