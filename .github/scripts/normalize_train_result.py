"""Extract the training pipeline JSON result from a captured CI log."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def extract_result(output: str) -> str:
    for line in output.splitlines():
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                json.loads(candidate)
            except json.JSONDecodeError:
                continue
            return candidate
    return output


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: normalize_train_result.py <train_log> <train_result.json>", file=sys.stderr)
        return 2
    source = Path(args[0])
    destination = Path(args[1])
    if not source.exists():
        print(f"missing training log: {source}", file=sys.stderr)
        return 1
    destination.write_text(extract_result(source.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
