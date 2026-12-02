#!/usr/bin/env bash
set -euo pipefail

HEAD_BRANCH="${1:?Usage: validate_branch.sh <branch-name>}"

uv run python -m banking_fti.governance.cli validate-branch \
  --branch "$HEAD_BRANCH" \
  --allow-release \
  --allow-protected
