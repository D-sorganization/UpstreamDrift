#!/usr/bin/env python3
"""Fail when the pinned Tools tree is missing a required upstream fix (#18445).

``scripts/config/tools_required_fixes.json`` names each Tools fix commit that a
pin bump must contain, with a marker the fix introduced and ``present_at``
pin commits reviewed as containing the fix. A fix counts as present only
when both hold: the marker text is in the pinned tree at ``vendor/ud-tools``,
and provenance binds the claim to the pin — either the claimed commit is an
ancestor of (or equal to) the Tools tree's own HEAD, or HEAD is exactly one
of the reviewed ``present_at`` pins (the binding available in shallow CI
checkouts, which lack the fix object). Marker text alone is forgeable, so
unverifiable provenance (HEAD unknown, or neither ancestry nor exact-pin
binding) fails closed.

Exit 0 when every fix is present, 1 otherwise.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess  # nosec B404 - fixed git invocation, no shell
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
    present_at: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name == "present_at":
                continue
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RequiredFix.{field.name} must be a non-blank string")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", self.commit):
            raise ValueError(
                "RequiredFix.commit must be a full 40-hex Tools commit SHA"
            )
        if (
            not isinstance(self.present_at, tuple)
            or not self.present_at
            or any(
                not isinstance(pin, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", pin)
                for pin in self.present_at
            )
        ):
            raise ValueError(
                "RequiredFix.present_at must be a non-empty tuple of "
                "full 40-hex Tools commit SHAs"
            )


def load_required_fixes(manifest: Path = MANIFEST_PATH) -> list[RequiredFix]:
    """Return the fixes listed in ``manifest``.

    Raises:
        ValueError: an entry is missing a field (including ``commit``) or
            carries an unknown field, so a forged record cannot silently
            drop its commit claim.
    """
    document = json.loads(manifest.read_text(encoding="utf-8"))
    fixes: list[RequiredFix] = []
    for entry in document["fixes"]:
        try:
            record = dict(entry)
            if "present_at" in record:
                record["present_at"] = tuple(record["present_at"])
            fixes.append(RequiredFix(**record))
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and "RequiredFix" in str(exc):
                raise
            raise ValueError(f"invalid required-fix record {entry!r}: {exc}") from exc
    return fixes


def _run_git(tools_root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        return subprocess.run(  # nosec B603
            [git, "-C", str(tools_root), *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _tools_head(tools_root: Path) -> str | None:
    """Return HEAD only when ``tools_root`` is its own git checkout root.

    An unpopulated submodule directory would otherwise resolve to the
    superproject HEAD, which proves nothing about the Tools pin.
    """
    top = _run_git(tools_root, "rev-parse", "--show-toplevel")
    if top is None or top.returncode != 0:
        return None
    if Path(top.stdout.strip()).resolve() != tools_root.resolve():
        return None
    head = _run_git(tools_root, "rev-parse", "HEAD")
    if head is None or head.returncode != 0:
        return None
    return head.stdout.strip() or None


def _commit_in_pin_history(tools_root: Path, head: str, commit: str) -> bool | None:
    """True/False for ancestry of ``commit`` in ``head``; None if unverifiable."""
    result = _run_git(tools_root, "merge-base", "--is-ancestor", commit, head)
    if result is None or result.returncode not in (0, 1):
        return None
    return result.returncode == 0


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
    head = _tools_head(tools_root)
    for fix in required:
        target = tools_root / fix.path
        if not target.is_file() or fix.marker not in target.read_text(encoding="utf-8"):
            errors.append(
                f"pinned Tools lacks {fix.commit} ({fix.summary}): "
                f"{fix.marker!r} not found in {fix.path}"
            )
        in_history = (
            _commit_in_pin_history(tools_root, head, fix.commit) if head else None
        )
        exact_pin = head is not None and any(
            head.lower() == pin.lower() for pin in fix.present_at
        )
        if in_history is not True and not exact_pin:
            errors.append(
                f"pinned Tools lacks {fix.commit} ({fix.summary}): "
                "commit provenance failed (claimed commit is not an ancestor "
                f"of pinned Tools HEAD {head} and HEAD is not a reviewed "
                f"present_at pin {list(fix.present_at)})"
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
