"""CI runner routing: explicit hosted opt-in, sensitive jobs stay local.

Every job this lane routes resolves through the *opt-in* expression: a run
lands on ``ubuntu-24.04`` only when the repository is public **and**
``vars.CI_RUNNER_MODE`` equals ``hosted`` (GitHub string comparison ignores
case, so any casing of that value is the same opt-in). Unset, unknown,
``local`` and
private-repo runs all resolve to the approved local lane
(``d-sorg-fleet-docker``). Note the live repository state: ``CI_RUNNER_MODE``
is already set to ``hosted`` (all five opt-in jobs executed on GitHub-hosted
runners at head ``722de79a``), so merging this routing change moves those
five jobs off the fleet immediately; clearing the variable (or setting any
other value) is the revert. The owner authorization naming each of the five
jobs was recorded on 2026-12-21 in issue #17004, following the #14698 pattern
for ``lighthouse-mobile``, and every opt-in workflow now carries that record
above the job it covers: a job may take the hosted branch only while its own
record stands.

Jobs that publish artifacts or reports, file incidents, hold credentials, or
are owner-pinned (issue #14698 for ``lighthouse-mobile``; the Sidekick
packaging hold; the digest-pinned vendored admission publisher) keep their
hardcoded fleet label: they stay local until the owner authorises hosted
execution and confirms hosted eligibility, secret scope, trusted checkout and
output equivalence for each of them.

The assertions below resolve each job's parsed ``runs-on`` through
``scripts.ci.runner_routing.resolve_runner`` — the same branch logic GitHub
evaluates — instead of matching the expression text, so a passing assertion
states which runner the job gets in that branch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci.runner_routing import ExpressionError, resolve_runner

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
PROVENANCE = (
    REPO_ROOT / "scripts/config/development_admission_publisher_provenance.json"
)

FLEET_DOCKER = "d-sorg-fleet-docker"
#: ubuntu-24.04 is chosen on its merits — a fixed image over the rolling
#: ubuntu-latest, whose 26.04 rollout ejected merge groups (a path a green
#: pull_request run never exercises). The ci-standard lane currently pins
#: ubuntu-latest instead (#14398/#14397); this PR does not reconcile the
#: two policies.
HOSTED_UBUNTU = "ubuntu-24.04"

#: Read-only validation jobs on the opt-in hosted lane: contents:read only,
#: no secrets, no issue/PR/artifact writes.
OPT_IN_ROUTED_JOBS: dict[str, tuple[str, ...]] = {
    "architecture-map-contract.yml": ("validate-map",),
    "ci-engine-models.yml": ("drake-urdf-drift",),
    "jaxsim-upgrade-guard.yml": ("jaxsim-upgrade-guard",),
    "maturin-movement-optimizer.yml": ("movement-optimizer-rust-parity",),
    "motion-matching-leaderboard.yml": ("check-leaderboard",),
}

#: The owner authorization record (#17004) that makes the opt-in lane
#: legitimate. It travels in the workflow file itself, above the job it
#: covers, following the #14698 pattern for ``lighthouse-mobile``: the issue
#: holding the record, the date it was recorded, and the owner's own words.
AUTHORIZATION_ISSUE = "#17004"
AUTHORIZATION_DATE = "2026-12-21"
AUTHORIZATION_QUOTE = "Authorize all five on hosted runners."

#: Credentials- or write-scoped jobs this lane deliberately keeps local:
#: publication jobs (contents/pull-requests writes), incident reporters
#: (issues: write), the credentialed Fleet Policy Gate (app private key),
#: and the artifact-publishing nightly render smoke.
SENSITIVE_LOCAL_JOBS: dict[str, tuple[str, ...]] = {
    "Verify-Issue-Closure.yml": ("verify-closure",),
    "api-parity-matrix-artifact.yml": ("publish",),
    "ci-requires-opensim.yml": ("report-nightly",),
    "cross-engine-equivalence.yml": ("report-nightly",),
    "cross-engine-leaderboard-publish.yml": ("publish",),
    "cross-engine-leaderboard.yml": ("regenerate",),
    "divergence-inventory-artifact.yml": ("publish",),
    "docker-security-scan.yml": ("trivy-scan",),
    "fleet-policy-gate.yml": ("fleet-policy-gate",),
    "issue-closure-policy.yml": ("validate",),
    # Nightly render smoke publishes the render-qc artifact and saves the
    # quarantine cache state; keep it on the local lane until hosted
    # execution is authorised for it.
    "render-preset-smoke.yml": ("smoke",),
}

#: Owner pin: issue #14698 (approved 2026-11-05) forbids hosted runners for
#: the Lighthouse receipt job; the in-file comment above the job records it.
OWNER_PINNED_LOCAL_JOBS: dict[str, tuple[str, ...]] = {
    "ci-standard.yml": ("lighthouse-mobile",),
}

#: Sidekick packaging hold: never re-route here while the hold stands.
SIDECAR_HOLD_JOBS: dict[str, tuple[str, ...]] = {
    "package-standalone-sidekick.yml": ("build-wheel", "smoke-test-wheel"),
    "release-sidekick-binary.yml": ("build-linux", "attach-to-release"),
}

#: Byte-identical vendored copy of a Repository_Management workflow whose
#: SHA-256 is pinned in PROVENANCE; its routing changes upstream and is
#: re-vendored, never patched here.
VENDORED_LOCAL_JOBS: dict[str, tuple[str, ...]] = {
    "reusable-admission-report-publisher.yml": ("publish-admission-report",),
}

#: Guard canaries: allowed to stay hosted-pinned so they run when the fleet
#: is down (they publish the routing verdict itself).
GUARD_CANARY_FILES = frozenset(
    {
        "local-only-runner-guard.yml",
        "runner-health-alert.yml",
    }
)

#: (private, CI_RUNNER_MODE) branches that must ALL stay on the local lane.
#: Only public + ``hosted`` (any casing; GitHub ignores case) may take the
#: hosted branch.
_STAY_LOCAL_MATRIX: list[tuple[bool, str | None]] = [
    (False, None),
    (False, ""),
    (False, "local"),
    (False, "auto"),
    (False, "hosted-but-typoed"),
    (True, None),
    (True, "local"),
    (True, "hosted"),
]

pytestmark = pytest.mark.unit


def _jobs(workflow_file: str) -> dict[str, Any]:
    data: Any = (WORKFLOW_DIR / workflow_file).read_text(encoding="utf-8")
    return (yaml.safe_load(data) or {}).get("jobs") or {}


def _all_workflow_paths() -> list[Path]:
    paths = sorted(WORKFLOW_DIR.glob("*.yml")) + sorted(WORKFLOW_DIR.glob("*.yaml"))
    assert paths, f"no workflows found under {WORKFLOW_DIR}"
    return paths


def _job_labels(job: dict[str, Any]) -> list[Any]:
    """The job's ``runs-on`` value(s); a list stays one composite value."""
    runs_on = job.get("runs-on")
    if runs_on is None:
        return []
    return [runs_on]


def test_public_hosted_opt_in_routes_the_opt_in_jobs_to_hosted() -> None:
    """The one hosted branch: public repository AND CI_RUNNER_MODE == 'hosted'."""
    for workflow_file, job_ids in OPT_IN_ROUTED_JOBS.items():
        jobs = _jobs(workflow_file)
        for job_id in job_ids:
            resolved = resolve_runner(
                jobs[job_id]["runs-on"], private=False, ci_runner_mode="hosted"
            )
            assert resolved == HOSTED_UBUNTU, (
                f"{workflow_file}::{job_id} resolved {resolved!r} on the "
                "explicit hosted opt-in"
            )


@pytest.mark.parametrize("private, ci_runner_mode", _STAY_LOCAL_MATRIX)
def test_unset_unknown_local_and_private_runs_stay_on_the_local_lane(
    private: bool, ci_runner_mode: str | None
) -> None:
    """Every non-opt-in branch keeps each routed job on the fleet label."""
    for workflow_file, job_ids in OPT_IN_ROUTED_JOBS.items():
        jobs = _jobs(workflow_file)
        for job_id in job_ids:
            resolved = resolve_runner(
                jobs[job_id]["runs-on"], private=private, ci_runner_mode=ci_runner_mode
            )
            assert resolved == FLEET_DOCKER, (
                f"{workflow_file}::{job_id} leaks to {resolved!r} when "
                f"private={private} and CI_RUNNER_MODE={ci_runner_mode!r}"
            )


@pytest.mark.parametrize(
    "private, ci_runner_mode", (*_STAY_LOCAL_MATRIX, (False, "hosted"))
)
def test_sensitive_and_pinned_jobs_never_leave_the_local_lane(
    private: bool, ci_runner_mode: str | None
) -> None:
    """Publication, incident-reporting, credentialed, pinned and hold jobs.

    Their runner resolves to the local fleet label in every context,
    including the explicit hosted opt-in — they are not in the offload.
    """
    for table in (
        SENSITIVE_LOCAL_JOBS,
        OWNER_PINNED_LOCAL_JOBS,
        SIDECAR_HOLD_JOBS,
        VENDORED_LOCAL_JOBS,
    ):
        for workflow_file, job_ids in table.items():
            jobs = _jobs(workflow_file)
            for job_id in job_ids:
                for value in _job_labels(jobs[job_id]):
                    assert _is_local_label(value, private, ci_runner_mode), (
                        f"{workflow_file}::{job_id} leaves the local lane when "
                        f"private={private} and CI_RUNNER_MODE={ci_runner_mode!r}"
                    )


def _is_local_label(value: Any, private: bool, ci_runner_mode: str | None) -> bool:
    if isinstance(value, (list, tuple)):
        return FLEET_DOCKER in [str(item) for item in value]
    return (
        resolve_runner(value, private=private, ci_runner_mode=ci_runner_mode)
        == FLEET_DOCKER
    )


def test_the_explicit_hosted_opt_in_lane_is_exactly_the_named_jobs() -> None:
    """Closed set over the whole tree, decided purely by resolved outcomes.

    A job counts as hosted-eligible only if it resolves to a hosted label on
    (public, 'hosted') *and* to the fleet label on (public, unset). Jobs on
    the pre-existing default-hosted (``!= 'local'``) routing resolve hosted
    with the variable unset, so they are not opt-in and are excluded;
    literals and canaries fail the first half. Exactly the five named
    read-only gates may take the hosted branch through the opt-in lane, and
    no workflow may add that branch silently.
    """
    opt_in_lane: set[str] = set()
    for path in _all_workflow_paths():
        if path.name in GUARD_CANARY_FILES:
            continue
        for job_id, job in _jobs(path.name).items():
            if not isinstance(job, dict):
                continue
            for value in _job_labels(job):
                if not isinstance(value, str):
                    continue
                try:
                    on_opt_in = resolve_runner(
                        value, private=False, ci_runner_mode="hosted"
                    )
                    on_unset = resolve_runner(value, private=False, ci_runner_mode=None)
                except ExpressionError:
                    # Runtime-resolved routing (pick-runner / matrix.os):
                    # no static branch outcome to claim here.
                    continue
                if on_opt_in == HOSTED_UBUNTU and on_unset == FLEET_DOCKER:
                    opt_in_lane.add(f"{path.name}::{job_id}")
    expected = {
        f"{workflow_file}::{job_id}"
        for workflow_file, job_ids in OPT_IN_ROUTED_JOBS.items()
        for job_id in job_ids
    }
    assert opt_in_lane == expected


def test_fleet_docker_hardcodes_are_exactly_the_named_local_set() -> None:
    """The hardcoded-label jobs form a closed, per-file-named set.

    Publication, incident-reporting, credentialed, owner-pinned, hold and
    vendored jobs stay literal. If any of them is later swapped for even the
    opt-in expression, test_sensitive_and_pinned_jobs_never_leave_the_local_lane
    fails on the (public, 'hosted') branch, so neither drift is silent.
    """
    hardcoding = {
        f"{path.name}::{job_id}"
        for path in _all_workflow_paths()
        if path.name not in GUARD_CANARY_FILES
        for job_id, job in _jobs(path.name).items()
        if isinstance(job, dict)
        for value in _job_labels(job)
        if _hardcodes_fleet_docker(value)
    }
    expected = {
        f"{workflow_file}::{job_id}"
        for table in (
            SENSITIVE_LOCAL_JOBS,
            OWNER_PINNED_LOCAL_JOBS,
            SIDECAR_HOLD_JOBS,
            VENDORED_LOCAL_JOBS,
        )
        for workflow_file, job_ids in table.items()
        for job_id in job_ids
    }
    assert hardcoding == expected


def _hardcodes_fleet_docker(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return FLEET_DOCKER in [str(item) for item in value]
    if not isinstance(value, str):
        return False
    return (
        FLEET_DOCKER in value
        and "CI_RUNNER_MODE" not in value
        and "pick-runner" not in value
    )


def test_vendored_admission_publisher_stays_bound_to_its_pinned_digest() -> None:
    """Protects the byte-identical vendored copy from edits in this repo.

    ``reusable-admission-report-publisher.yml`` mirrors a
    Repository_Management workflow; its published bytes are contractual. A
    byte change here breaks the provenance binding, so routing changes
    upstream and is re-vendored instead — never patched in place.
    """
    manifest = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    digest = hashlib.sha256(
        (WORKFLOW_DIR / "reusable-admission-report-publisher.yml").read_bytes()
    ).hexdigest()

    assert manifest["workflow_sha256"] == digest, (
        "the vendored admission publisher was edited here; change it upstream in "
        "Repository_Management and re-vendor instead"
    )


def test_local_only_runner_guard_rejects_a_hosted_pinned_job_and_accepts_the_lane(
    tmp_path: Path,
) -> None:
    """The routing gate has teeth: a literally hosted-pinned job fails it.

    The guard classifies fleet-bound routing by the ``d-sorg-fleet``
    substring, so asserting only that it accepts the current tree would
    prove nothing. A synthetic hosted-pinned workflow must be rejected, and
    a synthetic job on this lane's opt-in expression must be accepted.
    """
    from scripts.check_local_only_workflows import _workflow_failures

    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    offender = workflow_dir / "synthetic-hosted-offender.yml"
    offender.write_text(
        "name: synthetic\non: push\njobs:\n  leak:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - run: echo leak\n",
        encoding="utf-8",
    )
    assert any(
        "hosted runner" in failure for failure in _workflow_failures(offender)
    ), "the local-only guard no longer rejects a hosted-pinned job"

    accepted = workflow_dir / "synthetic-opt-in.yml"
    accepted.write_text(
        "name: synthetic\non: push\njobs:\n  gate:\n    runs-on: ${{ "
        "!github.event.repository.private && vars.CI_RUNNER_MODE == 'hosted' "
        "&& 'ubuntu-24.04' || 'd-sorg-fleet-docker' }}\n"
        "    steps:\n      - run: echo ok\n",
        encoding="utf-8",
    )
    assert _workflow_failures(accepted) == []


def _comment_block_above_job(workflow_file: str, job_id: str) -> str:
    """The contiguous comment block that sits directly above a job key."""
    lines = (WORKFLOW_DIR / workflow_file).read_text(encoding="utf-8").splitlines()
    key = f"  {job_id}:"
    index = next(
        position for position, line in enumerate(lines) if line.rstrip() == key
    )
    block: list[str] = []
    for line in reversed(lines[:index]):
        if not line.strip():
            if block:
                break
            continue
        if not line.lstrip().startswith("#"):
            break
        block.append(line)
    return "\n".join(reversed(block))


def _opt_in_job_ids() -> list[tuple[str, str]]:
    return [
        (workflow_file, job_id)
        for workflow_file, job_ids in OPT_IN_ROUTED_JOBS.items()
        for job_id in job_ids
    ]


def _record_token(workflow_file: str, job_id: str) -> str:
    """The ``workflow::job`` spelling the issue and the record use."""
    return f"{Path(workflow_file).stem}::{job_id}"


@pytest.mark.parametrize("workflow_file, job_id", _opt_in_job_ids())
def test_each_opt_in_job_records_the_owner_authorization_above_it(
    workflow_file: str, job_id: str
) -> None:
    """No opt-in job may take the hosted branch without its own record.

    The record is the workflow file's own comment block above the job, and it
    must carry the issue, the date and the owner's quoted words -- a citation
    that can be checked, not a paraphrase.
    """
    record = _comment_block_above_job(workflow_file, job_id)

    assert record, f"{workflow_file}::{job_id} carries no record above the job"
    for required in (AUTHORIZATION_ISSUE, AUTHORIZATION_DATE, AUTHORIZATION_QUOTE):
        assert required in record, (
            f"{workflow_file}::{job_id} record is missing {required!r}:\n{record}"
        )
    assert _record_token(workflow_file, job_id) in record, (
        f"{workflow_file}::{job_id} record does not name the job it covers"
    )


def test_each_record_authorizes_only_the_job_it_sits_above() -> None:
    """The authorization is per job, so no record may claim a neighbour.

    Copying one record into another workflow would otherwise move a job the
    owner never named onto the hosted lane, and the record itself would look
    complete.
    """
    qualified = {
        _record_token(workflow_file, job_id)
        for workflow_file, job_id in _opt_in_job_ids()
    }
    for workflow_file, job_id in _opt_in_job_ids():
        record = _comment_block_above_job(workflow_file, job_id)
        named = {token for token in qualified if token in record}
        assert named == {_record_token(workflow_file, job_id)}, (
            f"{workflow_file}::{job_id} record names {sorted(named)}"
        )
