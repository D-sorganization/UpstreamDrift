"""Merge-queue runs must scope the test lanes like a pull request (RM#1900).

On a ``merge_group`` event ``github.base_ref`` is empty and there is no
``github.event.before``. Without explicit handling, ``tests`` fell through to
the whole-``src`` coverage lane (11.8 % against a 75 % floor) and
``unit-test-gate`` had no ``origin/main`` for the Tools child-copy guard, so
every queued PR failed regardless of its content.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"


def _job(name: str) -> dict[str, Any]:
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"][name]
    return job


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    for step in job["steps"]:
        if step.get("name") == name:
            return step
    raise AssertionError(f"step {name!r} not found")


@pytest.mark.unit
def test_core_tests_diff_against_merge_group_base() -> None:
    run = _step(_job("tests"), "Run Core Test Suite")["run"]
    assert 'github.event_name }}" = "merge_group"' in run
    assert 'diff_base="${{ github.event.merge_group.base_sha }}"' in run


@pytest.mark.unit
def test_changed_paths_checkout_avoids_full_fetch() -> None:
    """changed-paths checkout must avoid full-history all-ref fetch (#14419)."""
    job = _job("changed-paths")
    checkout_steps = [
        s for s in job["steps"] if "actions/checkout" in s.get("uses", "")
    ]
    # One bounded attempt and its retry (#17831); both must stay shallow.
    assert len(checkout_steps) == 2
    for step in checkout_steps:
        fetch_depth = step.get("with", {}).get("fetch-depth")
        assert fetch_depth == 1, "checkout must be shallow (1) to prevent a hang"
    detect_step = _step(job, "Detect non-docs changes")["run"]
    assert 'git fetch --no-tags --depth=1 origin "${BASE_REF}"' in detect_step
    assert 'changed=$(git diff --name-only "origin/${BASE_REF}" HEAD)' in detect_step
