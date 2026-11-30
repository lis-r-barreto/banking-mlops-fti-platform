"""Write DVC remote credentials from environment to .dvc/config.local."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    user = os.environ.get("DAGSHUB_USER", "")
    token = os.environ.get("DAGSHUB_TOKEN", "")
    if not user or not token:
        print("DAGSHUB_USER/DAGSHUB_TOKEN not set; skipping DVC credentials.")
        return 0
    if "\n" in user or "\n" in token:
        print("Refusing DVC credentials containing newlines.", file=sys.stderr)
        return 1
    dvc_dir = Path(".dvc")
    dvc_dir.mkdir(exist_ok=True)
    dvc_dir.chmod(0o700)
    path = dvc_dir / "config.local"
    path.write_text(
        f"['remote \"origin\"']\n    auth = basic\n    user = {user}\n    password = {token}\n",
        encoding="utf-8",
    )
    path.chmod(0o600)
    print("Wrote .dvc/config.local with DVC remote credentials.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
