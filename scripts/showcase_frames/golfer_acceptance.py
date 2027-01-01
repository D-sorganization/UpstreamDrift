"""Fail-closed post-appearance acceptance gate (#18390 panel point 5).

Measurements and their limits stay in the private lane: this runner takes only a
true/false verdict per check and emits a receipt with no paths or values.

Usage: python -m scripts.showcase_frames.golfer_acceptance VERDICTS.json HEAD
       RECEIPT.json [NAME=ARTIFACT ...]
Exit status is 0 only for ``passed``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

CHECKS = (
    "hinge",
    "twist",
    "segment_length",
    "grip_contact",
    "penetration",
    "gaps",
    "rom",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt(
    results: Mapping[str, bool], head: str, artifacts: Mapping[str, Path]
) -> dict[str, object]:
    """Build the receipt; an unmeasured check can never count as a pass.

    Raises:
        ValueError: unknown check, non-boolean verdict or abbreviated head.
    """
    if set(results) - set(CHECKS):
        raise ValueError("unknown check name")
    if not all(isinstance(value, bool) for value in results.values()):
        raise ValueError("verdicts must be true or false")
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("head must be a full commit SHA")
    checks = {
        name: ("passed" if results[name] else "failed")
        if name in results
        else "not run"
        for name in CHECKS
    }
    if "failed" in checks.values():
        overall = "failed"
    elif "not run" in checks.values():
        overall = "not run"
    else:
        overall = "passed"
    return {
        "result": overall,
        "head": head,
        "checks": checks,
        "sha256": {name: _sha256(path) for name, path in artifacts.items()},
    }


def main(argv: Sequence[str]) -> int:
    """Write the receipt for ``argv`` and return the exit status."""
    verdicts, head, target, *pairs = argv
    artifacts = {k: Path(v) for k, v in (pair.split("=", 1) for pair in pairs)}
    out = receipt(json.loads(Path(verdicts).read_text("utf-8")), head, artifacts)
    Path(target).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0 if out["result"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
