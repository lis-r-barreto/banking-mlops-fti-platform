"""Restore dvc.lock from a repository_dispatch client_payload."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MAX_LOCK_BYTES = 64_000


def main() -> int:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        print("GITHUB_EVENT_PATH not set; leaving dvc.lock untouched.")
        return 0
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    lock = event.get("client_payload", {}).get("dvc", {}).get("lock", "")
    if not lock:
        print("No dvc.lock in dispatch payload; downstream CT will bootstrap features.")
        return 0
    if not isinstance(lock, str):
        print("Invalid dvc.lock payload (not a string); refusing to write it.", file=sys.stderr)
        return 1
    if len(lock.encode("utf-8")) > MAX_LOCK_BYTES:
        print("Invalid dvc.lock payload (too large); refusing to write it.", file=sys.stderr)
        return 1
    Path("dvc.lock").write_text(lock, encoding="utf-8")
    print(f"Restored dvc.lock from dispatch payload ({len(lock)} chars).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
