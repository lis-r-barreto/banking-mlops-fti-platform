"""Helpers to extract the training pipeline JSON result from a captured CI log."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path


def find_json_line(output: str) -> str | None:
    """Return the first parsable JSON object line from the log, or ``None`` when absent."""
    for line in output.splitlines():
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                json.loads(candidate)
            except json.JSONDecodeError:
                continue
            return candidate
    return None


def extract_result(output: str) -> str:
    """Return the JSON result line, falling back to the raw output when no JSON is present."""
    found = find_json_line(output)
    if found is None:
        return output
    return found


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract a training JSON result from a CI log.")
    parser.add_argument("--log", required=True, help="Path to the captured training log.")
    parser.add_argument("--out", required=True, help="Path to write the extracted JSON result to.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when no JSON training result line is present in the log.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Extract the training JSON result from a captured log and write it to ``--out``."""
    args = _parse_args(argv)
    log_path = Path(args.log)
    if not log_path.is_file():
        print(f"missing training log: {log_path}", file=sys.stderr)
        return 1
    output = log_path.read_text(encoding="utf-8")
    found = find_json_line(output)
    if args.strict and found is None:
        print("No JSON training result found in the log.", file=sys.stderr)
        return 1
    result = output if found is None else found
    Path(args.out).write_text(result, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
