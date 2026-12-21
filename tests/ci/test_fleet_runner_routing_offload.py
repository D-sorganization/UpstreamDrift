"""Every scheduled/CI workflow must route through the reversible hosted fast lane.

The fleet Docker label is only reachable when ``vars.CI_RUNNER_MODE`` says so, so
a job that hardcodes the label queues forever whenever the local fleet hosts are
offline. ``local-only-runner-guard.yml`` accepts either an approved local route or
the reversible expression; this pins the second half — that no job silently pins
itself to the fleet.

Two exemptions are asserted as a closed set so neither can grow: Sidekick packaging,
which is under an owner hold, and the digest-pinned vendored copy of
Repository_Management's admission publisher, whose routing must change upstream.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
PROVENANCE = (
    REPO_ROOT / "scripts/config/development_admission_publisher_provenance.json"
)

# Guard's own canary allowlist (see local-only-runner-guard.yml).
GUARD_ALLOWLIST_FILES = frozenset(
    {
        "local-only-runner-guard.yml",
        "runner-health-alert.yml",
    }
)
# Sidekick packaging hold: hardcoded fleet label is intentional.
SIDECAR_HOLD_FILES = frozenset(
    {
        "package-standalone-sidekick.yml",
        "release-sidekick-binary.yml",
    }
)
# Byte-identical vendored copy of a Repository_Management workflow whose SHA-256 is
# pinned in scripts/config/development_admission_publisher_provenance.json and bound
# to a provider commit. Re-routing it here would break that provenance binding, so it
# has to change upstream in Repository_Management first.
VENDORED_DIGEST_PINNED_FILES = frozenset({"reusable-admission-report-publisher.yml"})

EXEMPT_FILES = SIDECAR_HOLD_FILES | VENDORED_DIGEST_PINNED_FILES

FLEET_DOCKER = "d-sorg-fleet-docker"
REVERSIBLE_MARKER = "CI_RUNNER_MODE"
# Jobs that resolve the label at runtime from a dispatcher step.
PICK_RUNNER_MARKER = "pick-runner"

pytestmark = pytest.mark.unit


def _workflow_paths() -> list[Path]:
    paths = sorted(WORKFLOW_DIR.glob("*.yml")) + sorted(WORKFLOW_DIR.glob("*.yaml"))
    assert paths, f"no workflows found under {WORKFLOW_DIR}"
    return paths


def _hardcoded_fleet_jobs(path: Path) -> list[str]:
    """Return ``job-id: runs-on`` for jobs pinned to the fleet Docker label."""
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return []
    offenders: list[str] = []
    for job_id, job in (data.get("jobs") or {}).items():
        if not isinstance(job, dict) or "runs-on" not in job:
            continue
        runs_on = job["runs-on"]
        values = runs_on if isinstance(runs_on, list) else [runs_on]
        for value in values:
            text = str(value)
            if FLEET_DOCKER not in text:
                continue
            if REVERSIBLE_MARKER in text or PICK_RUNNER_MARKER in text:
                continue
            offenders.append(f"{job_id}: {text}")
    return offenders


def test_no_workflow_hardcodes_the_fleet_docker_runner_label() -> None:
    """Only the guard canaries, the Sidekick hold and vendored copies may pin it."""
    offenders = [
        f"{path.name}::{detail}"
        for path in _workflow_paths()
        if path.name not in GUARD_ALLOWLIST_FILES | EXEMPT_FILES
        for detail in _hardcoded_fleet_jobs(path)
    ]

    assert not offenders, (
        "workflows pin jobs to the fleet Docker runner instead of the reversible "
        "CI_RUNNER_MODE hosted fast lane: " + "; ".join(offenders)
    )


def test_the_fleet_docker_exemptions_are_exactly_the_hold_and_the_vendored_copy() -> (
    None
):
    """The exemption set above is load-bearing and closed.

    Each exempt file must still hardcode the label — otherwise it should be dropped
    from the exemption — and no other non-canary workflow may hardcode it.
    """
    hardcoding = {
        path.name
        for path in _workflow_paths()
        if path.name not in GUARD_ALLOWLIST_FILES and _hardcoded_fleet_jobs(path)
    }
    assert hardcoding == set(EXEMPT_FILES)


def test_vendored_admission_publisher_stays_bound_to_its_pinned_digest() -> None:
    """Protects the exemption above from being edited away by accident.

    ``reusable-admission-report-publisher.yml`` is a vendored mirror of a
    Repository_Management workflow, so its bytes are contractual: routing there must
    change upstream and be re-vendored, never patched in this repo.
    """
    manifest = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    digest = hashlib.sha256(
        (WORKFLOW_DIR / "reusable-admission-report-publisher.yml").read_bytes()
    ).hexdigest()

    assert manifest["workflow_sha256"] == digest, (
        "the vendored admission publisher was edited here; change it upstream in "
        "Repository_Management and re-vendor instead"
    )


def test_local_only_runner_guard_still_accepts_the_routing_of_every_workflow() -> None:
    """The repo's own routing gate reports no hosted leakage on this tree.

    Exercised per file rather than through the script's ``main`` so the check does
    not depend on the pull-request environment variables CI sets.
    """
    from scripts.check_local_only_workflows import _workflow_failures

    failures = [
        failure for path in _workflow_paths() for failure in _workflow_failures(path)
    ]

    assert not failures, "local-only runner guard rejects the tree: " + "; ".join(
        failures
    )
