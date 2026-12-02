"use strict";

const { execFileSync } = require("node:child_process");

/**
 * Fetch remote refs from origin.
 */
function fetchOrigin(refSpecs) {
  execFileSync("git", ["fetch", "origin", ...refSpecs], { stdio: "inherit" });
}

/**
 * Invoke `banking_fti.governance.cli plan-promotion` and parse its JSON plan.
 */
function runPlanPromotion(stage, extraArgs, openPrs) {
  const stdout = execFileSync(
    "uv",
    [
      "run",
      "python",
      "-m",
      "banking_fti.governance.cli",
      "plan-promotion",
      "--stage",
      stage,
      ...extraArgs,
      "--open-prs-json",
      JSON.stringify(openPrs),
    ],
    { encoding: "utf8" },
  );
  return JSON.parse(stdout);
}

module.exports = { fetchOrigin, runPlanPromotion };
