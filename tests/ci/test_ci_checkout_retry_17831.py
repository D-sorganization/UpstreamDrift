"""A hung checkout must cost minutes and one retry, not the job (#17831).

Six approved pull requests left the merge queue on 2026-12-28 because
``actions/checkout`` hung on a hosted runner until the job limit cancelled it.
``CI Standard`` owns ``quality-gate``, the only required context, so every
checkout in it must be bounded and retried once, and the retry must fail closed.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

CI_STANDARD = Path(__file__).resolve().parents[2] / ".github/workflows/ci-standard.yml"
CHECKOUT = "actions/checkout@"
# Slowest of 1,452 successful checkouts sampled on 2026-12-28 was 129 seconds.
MAX_STEP_MINUTES = 5
Step = dict[str, Any]


def _jobs() -> dict[str, dict[str, Any]]:
    """Return every CI Standard job that checks out a repository."""
    jobs = yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8"))["jobs"]
    return {
        name: job
        for name, job in jobs.items()
        if any(CHECKOUT in str(step.get("uses", "")) for step in job.get("steps", []))
    }


JOBS = _jobs()


def _attempts(steps: list[Step]) -> Iterator[tuple[Step, Step]]:
    """Yield each first checkout with the step that immediately follows it."""
    index = 0
    while index < len(steps):
        if CHECKOUT not in str(steps[index].get("uses", "")):
            index += 1
            continue
        yield steps[index], steps[index + 1] if index + 1 < len(steps) else {}
        index += 2


def test_the_contract_covers_the_required_workflow() -> None:
    """An empty or shrunken inventory would make every other check vacuous."""
    assert {"changed-paths", "unit-test-gate", "tests"} <= set(JOBS)


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_checkout_is_bounded_and_retried_once(name: str) -> None:
    """The first attempt may fail; its identical retry decides the job."""
    for first, retry in _attempts(JOBS[name]["steps"]):
        assert first.get("continue-on-error") is True, first
        assert "if" not in first, first
        assert retry.get("uses") == first["uses"], (first, retry)
        assert retry.get("if") == f"steps.{first['id']}.outcome != 'success'"
        assert "continue-on-error" not in retry, "the retry must fail closed"
        assert retry.get("with") == first.get("with"), "attempts must not drift"


@pytest.mark.parametrize("name", sorted(JOBS))
def test_two_hung_checkouts_fit_inside_the_job_budget(name: str) -> None:
    """Both attempts must time out by themselves before the job limit."""
    for attempt in _attempts(JOBS[name]["steps"]):
        minutes = [step.get("timeout-minutes", 0) for step in attempt]
        assert all(0 < value <= MAX_STEP_MINUTES for value in minutes), minutes
        assert sum(minutes) < JOBS[name]["timeout-minutes"], minutes


def test_full_history_checkouts_say_why() -> None:
    """Full history is the slow path, so each first attempt justifies it."""
    lines = CI_STANDARD.read_text(encoding="utf-8").splitlines()
    unexplained = []
    for number, line in enumerate(lines):
        if line.strip() != "fetch-depth: 0":
            continue
        step = max(i for i in range(number) if lines[i].startswith("      - "))
        block = "\n".join(lines[step:number])
        if "name: Retry Checkout" not in block and "# Full history:" not in block:
            unexplained.append(number + 1)
    assert unexplained == []
