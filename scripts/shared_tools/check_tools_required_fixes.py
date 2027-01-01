#!/usr/bin/env python3
"""Fail when the pinned Tools tree is missing a required upstream fix (#18445).

``scripts/config/tools_required_fixes.json`` names each Tools fix commit that a
pin bump must contain, with a marker the fix introduced. The markers are read
from ``vendor/ud-tools``, so the check needs no Tools history and works on the
shallow checkout CI makes.

Exit 0 when every fix is present, 1 otherwise.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = _REPO_ROOT / "scripts" / "config" / "tools_required_fixes.json"
TOOLS_ROOT = _REPO_ROOT / "vendor" / "ud-tools"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequiredFix:
    """One Tools fix commit and the text that proves the tree contains it."""

    commit: str
    summary: str
    path: str
    marker: str

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RequiredFix.{field.name} must be a non-blank string")


def load_required_fixes(manifest: Path = MANIFEST_PATH) -> list[RequiredFix]:
    """Return the fixes listed in ``manifest``."""
    document = json.loads(manifest.read_text(encoding="utf-8"))
    return [RequiredFix(**entry) for entry in document["fixes"]]


def missing_fixes(required: Sequence[RequiredFix], tools_root: Path) -> list[str]:
    """Return one message per fix absent from the Tools tree at ``tools_root``.

    Raises:
        ValueError: ``required`` is empty or the tree is not populated.
    """
    if not required:
        raise ValueError("at least one required fix must be listed")
    if not (tools_root / "src").is_dir():
        raise ValueError(f"Tools tree is not populated: {tools_root}")
    errors: list[str] = []
    for fix in required:
        target = tools_root / fix.path
        if not target.is_file() or fix.marker not in target.read_text(encoding="utf-8"):
            errors.append(
                f"pinned Tools lacks {fix.commit} ({fix.summary}): "
                f"{fix.marker!r} not found in {fix.path}"
            )
    return errors


def main() -> int:
    """Log every missing fix and return the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    errors = missing_fixes(load_required_fixes(), TOOLS_ROOT)
    for error in errors:
        logger.error(error)
    if not errors:
        logger.info("Pinned Tools contains every required fix.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
