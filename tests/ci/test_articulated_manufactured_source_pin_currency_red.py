"""Corrective RED contract for stale governed source pins (#16743).

The manufactured-solution authority record pins every governed input module by
SHA-256, so a reader can tell which source produced the published residuals.
Commit 3aa1595f12 landed that record together with a pin for
``src/shared/python/anthropometrics/estimators/from_de_leva.py`` that matched no
blob ever committed: the record was generated from an uncommitted draft of the
file. The only test that compares the pins with the tree lives under
``tests/research`` (``scientific``), which the required PR lanes never run, so
the discrepancy surfaced solely in the daily ``CI Optional Stack`` schedule and
stayed red for ten consecutive scheduled runs before #16743 was filed.

This gate moves that single check into the ``unit`` lane so the pull request
that breaks a pin fails instead of the next ten scheduled runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.research.proximal_distal_energy import (
    run_articulated_manufactured_solution as runner,
)

pytestmark = [pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[2]
RECORD = (
    ROOT
    / "docs/research/proximal_distal_energy_transfer/data/articulated_manufactured_solution.json"
)


def _committed_pins() -> dict[str, str]:
    """Return the record's governed source digest map.

    Raises:
        AssertionError: the record carries no usable ``source_sha256`` object.
    """

    if not RECORD.is_file():
        raise AssertionError(f"Manufactured-solution record is missing: {RECORD}")
    pins = json.loads(RECORD.read_text(encoding="utf-8")).get("source_sha256")
    if not isinstance(pins, dict) or not pins:
        raise AssertionError("Record must carry a non-empty 'source_sha256' object")
    for path, digest in pins.items():
        if not isinstance(path, str) or not isinstance(digest, str):
            raise AssertionError(f"Non-string source pin entry: {path!r} -> {digest!r}")
        if len(digest) != 64:
            raise AssertionError(f"Source pin is not a SHA-256 hex digest: {path}")
    return pins


def test_source_pin_register_matches_the_governed_source_paths() -> None:
    """Every governed input is pinned, and nothing untracked is pinned."""

    committed = set(_committed_pins())
    governed = set(runner.SOURCE_PATHS)
    if committed != governed:
        missing = sorted(governed - committed)
        extra = sorted(committed - governed)
        raise AssertionError(
            "Record source pins drifted out of the governed register: "
            f"missing={missing} extra={extra}"
        )


def test_committed_source_pins_match_the_checked_out_sources() -> None:
    """A committed pin must be the digest of the file as it stands on main.

    A pin that names a content no commit ever produced cannot certify the
    published residuals, and it cannot be repaired by re-running the schedule.
    """

    live = runner.governed_source_sha256()
    stale = sorted(
        path
        for path, expected in _committed_pins().items()
        if live.get(path) != expected
    )
    if stale:
        raise AssertionError(
            "Committed source_sha256 pins do not match the tree; regenerate the "
            "record's pins for: " + ", ".join(stale)
        )


@pytest.mark.parametrize("path", sorted(runner.SOURCE_PATHS))
def test_every_governed_source_path_exists(path: str) -> None:
    """Pinning a path the release does not ship would silently under-govern."""

    if not (ROOT / path).is_file():
        raise AssertionError(f"Governed source path is not in the release: {path}")
