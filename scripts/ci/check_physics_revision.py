"""Keep the ``upstream_physics`` physics revision and crate version in step (#18564).

Checks that the revision Python requires equals the crate's, and that every
revision in ``physics_revisions.json`` shipped under a newer crate version than
the one before it, so a revision change cannot reuse a wheel version.

Usage:
    python scripts/ci/check_physics_revision.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE = "rust_core/upstream-physics"
LEDGER = f"{CRATE}/physics_revisions.json"


@dataclass(frozen=True)
class RevisionState:
    """The revision and version facts read from one checkout."""

    crate_revision: int
    python_required: int
    crate_version: str
    wheel_version: str
    ledger: dict[int, str]


def _release(version: str) -> tuple[int, ...]:
    """Parse ``X.Y.Z``; raises ValueError for anything else."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"crate version must be X.Y.Z, got {version!r}")
    return tuple(int(part) for part in version.split("."))


def _constant(path: Path, pattern: str) -> int:
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        raise ValueError(f"{path}: no match for {pattern!r}")
    return int(match.group(1))


def _toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def read_state(repo_root: Path) -> RevisionState:
    """Read the revision state of ``repo_root``.

    Raises:
        OSError: a source file is missing.
        ValueError: a revision constant or the ledger cannot be parsed.
    """
    version = _toml(repo_root / CRATE / "Cargo.toml")["package"]["version"]
    if not isinstance(version, str):  # ``version.workspace = true``
        version = _toml(repo_root / "Cargo.toml")["workspace"]["package"]["version"]
    ledger = json.loads((repo_root / LEDGER).read_text(encoding="utf-8"))
    return RevisionState(
        crate_revision=_constant(
            repo_root / CRATE / "src/lib.rs",
            r"^const PHYSICS_REVISION: u32 = (\d+);",
        ),
        python_required=_constant(
            repo_root / "src/shared/python/physics/rust_kernel.py",
            r"^MIN_PHYSICS_REVISION = (\d+)",
        ),
        crate_version=version,
        wheel_version=_toml(repo_root / CRATE / "pyproject.toml")["project"]["version"],
        ledger={int(key): value for key, value in ledger.items()},
    )


def find_problems(state: RevisionState) -> list[str]:
    """Return one message per violated rule; empty when consistent."""
    problems: list[str] = []
    revision = state.crate_revision
    if state.python_required != revision:
        problems.append(
            f"MIN_PHYSICS_REVISION {state.python_required} does not match the "
            f"crate PHYSICS_REVISION {revision}"
        )
    if state.wheel_version != state.crate_version:
        problems.append(
            f"{CRATE}/pyproject.toml version {state.wheel_version} differs from "
            f"the Cargo version {state.crate_version}"
        )
    history = sorted(state.ledger.items())
    for (old, old_version), (new, new_version) in zip(
        history, history[1:], strict=False
    ):
        if _release(new_version) <= _release(old_version):
            problems.append(
                f"revision {new} reuses crate version {new_version} (revision "
                f"{old} had {old_version}); bump the crate version"
            )
    if revision not in state.ledger:
        problems.append(
            f"PHYSICS_REVISION {revision} is not recorded in {LEDGER}; bump the "
            "crate version and add the pair"
        )
    elif _release(state.crate_version) < _release(state.ledger[revision]):
        problems.append(
            f"crate version {state.crate_version} is older than "
            f"{state.ledger[revision]}, recorded for revision {revision}"
        )
    return problems


def main() -> int:
    """Check this checkout; exit 1 on any violation."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    problems = find_problems(read_state(REPO_ROOT))
    for problem in problems:
        logger.error(problem)
    if not problems:
        logger.info("upstream_physics revision and crate version are consistent")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
