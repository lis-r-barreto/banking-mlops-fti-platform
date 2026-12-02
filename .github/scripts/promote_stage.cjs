"use strict";

const { applyPrPlan } = require("./apply_pr_plan.cjs");
const { fetchOrigin, runPlanPromotion } = require("./governance_cli.cjs");

/**
 * Plan and idempotently apply a single-stage GitFlow PR promotion.
 * Supports: "feature-to-develop", "release-to-main", "main-to-develop".
 */
async function runStagePromotion({ github, core, context, stage }) {
  const { owner, repo } = context.repo;
  const branch = context.ref.replace("refs/heads/", "");

  let head;
  let base;
  let extraArgs;
  let noopMessage;

  if (stage === "feature-to-develop") {
    fetchOrigin(["develop:refs/remotes/origin/develop"]);
    head = branch;
    base = "develop";
    extraArgs = ["--feature-branch", branch, "--commit-range", "origin/develop..HEAD"];
    noopMessage = `No PR update needed for ${branch} -> develop.`;
  } else if (stage === "release-to-main") {
    head = branch;
    base = "main";
    extraArgs = ["--release-branch", branch];
    noopMessage = `No PR update needed for ${branch} -> main.`;
  } else if (stage === "main-to-develop") {
    fetchOrigin(["develop:refs/remotes/origin/develop"]);
    head = "main";
    base = "develop";
    extraArgs = ["--commit-range", "origin/develop..HEAD"];
    noopMessage = "No main -> develop back-merge PR needed.";
  } else {
    throw new Error(`Unsupported promotion stage: ${stage}`);
  }

  const { data: openPrs } = await github.rest.pulls.list({
    owner,
    repo,
    state: "open",
    head: `${owner}:${head}`,
    base,
  });

  const plan = runPlanPromotion(stage, extraArgs, openPrs);
  await applyPrPlan({ github, core, owner, repo, plan, noopMessage });
}

module.exports = { runStagePromotion };
