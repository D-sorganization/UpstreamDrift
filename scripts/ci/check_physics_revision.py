"""Keep the ``upstream_physics`` physics revision and crate version in step (#18564).

Checks that the revision Python requires equals the crate's, and that every
revision in ``physics_revisions.json`` shipped under a newer crate version than
the one before it. With ``--base-ref`` the checkout is also compared with that
trusted commit, so a revision change cannot reuse a wheel version by rewriting
its own ledger.

Usage:
    python scripts/ci/check_physics_revision.py [--base-ref REF]
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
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


#: Returns the text of a repo-relative file, or None when it does not exist.
Reader = Callable[[str], str | None]


def _required(read: Reader, path: str) -> str:
    text = read(path)
    if text is None:
        raise ValueError(f"{path}: file is missing")
    return text


def _constant(read: Reader, path: str, pattern: str) -> int:
    match = re.search(pattern, _required(read, path), re.MULTILINE)
    if match is None:
        raise ValueError(f"{path}: no match for {pattern!r}")
    return int(match.group(1))


def _toml(read: Reader, path: str) -> dict:
    return tomllib.loads(_required(read, path))


def _state_from(read: Reader) -> RevisionState:
    """Build the revision state from ``read``; a missing ledger is empty."""
    version = _toml(read, f"{CRATE}/Cargo.toml")["package"]["version"]
    if not isinstance(version, str):  # ``version.workspace = true``
        version = _toml(read, "Cargo.toml")["workspace"]["package"]["version"]
    ledger = json.loads(read(LEDGER) or "{}")
    return RevisionState(
        crate_revision=_constant(
            read,
            f"{CRATE}/src/lib.rs",
            r"^const PHYSICS_REVISION: u32 = (\d+);",
        ),
        python_required=_constant(
            read,
            "src/shared/python/physics/rust_kernel.py",
            r"^MIN_PHYSICS_REVISION = (\d+)",
        ),
        crate_version=version,
        wheel_version=_toml(read, f"{CRATE}/pyproject.toml")["project"]["version"],
        ledger={int(key): value for key, value in ledger.items()},
    )


def read_state(repo_root: Path) -> RevisionState:
    """Read the revision state of the ``repo_root`` checkout.

    Raises:
        ValueError: a source file is missing or cannot be parsed.
    """

    def read(path: str) -> str | None:
        file = repo_root / path
        return file.read_text(encoding="utf-8") if file.is_file() else None

    return _state_from(read)


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )


def read_base_state(repo_root: Path, ref: str) -> RevisionState:
    """Read the revision state committed at ``ref`` of ``repo_root``.

    Raises:
        ValueError: ``ref`` is not a readable commit, or a source file is
            missing from it or cannot be parsed.
    """
    commit = f"{ref}^{{commit}}"
    if _git(
        repo_root, "rev-parse", "--verify", "--quiet", "--end-of-options", commit
    ).returncode:
        raise ValueError(f"cannot read base ref {ref!r}")

    def read(path: str) -> str | None:
        shown = _git(repo_root, "show", f"{ref}:{path}")
        return None if shown.returncode else shown.stdout

    return _state_from(read)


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


def find_transition_problems(base: RevisionState, head: RevisionState) -> list[str]:
    """Return one message per rule that the change from ``base`` violates."""
    problems: list[str] = []
    old, new = base.crate_revision, head.crate_revision
    if new < old:
        problems.append(f"PHYSICS_REVISION went backwards from {old} to {new}")
    elif new > old and _release(head.crate_version) <= _release(base.crate_version):
        problems.append(
            f"PHYSICS_REVISION changed from {old} to {new} but crate version "
            f"{head.crate_version} is not newer than {base.crate_version}; bump "
            "the crate version"
        )
    problems.extend(
        f"recorded history changed: revision {revision} was {version} in {LEDGER}"
        for revision, version in sorted(base.ledger.items())
        if head.ledger.get(revision) != version
    )
    return problems


def main(argv: Sequence[str] = ()) -> int:
    """Check this checkout; exit 1 on any violation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", help="trusted commit to compare with")
    base_ref = parser.parse_args(argv).base_ref
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    head = read_state(REPO_ROOT)
    problems = find_problems(head)
    if base_ref is not None:
        base = read_base_state(REPO_ROOT, base_ref)
        problems += find_transition_problems(base, head)
    for problem in problems:
        logger.error(problem)
    if not problems:
        logger.info("upstream_physics revision and crate version are consistent")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
