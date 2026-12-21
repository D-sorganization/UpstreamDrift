"""Contracts for the report-only PR body lint caller (#16960, RM #2427, #16925)."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from types import SimpleNamespace

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pr-body-lint.yml"
#: The one shared startup/status layer both module steps invoke.
PROBE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "pr_body_lint_status.py"
# Recorded output of the Repository_Management closes-link parser.
CONTRACT_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "ci" / "pr_closes_check_contract.json"
)
# Repository_Management commit the contract was recorded from. It is
# provenance, not a call target: UpstreamDrift is public and GitHub will not
# expand a private reusable workflow into its runs.
# A public commit SHA, not a credential. Do not add `pragma: allowlist
# secret`: `detect-secrets scan --only-allowlisted` disables the allowlist
# filter to verify pragma'd lines, so a pragma here turns the public SHA
# into a reported finding and fails the whole-tree merge_group step.
RM_RECORDING_SHA = "4124237d25c8e16b8a92f1a6243400769b5337fe"
# The issue (#16925) names these prefixes explicitly.
REQUIRED_EXEMPT_PREFIXES = ("chore", "docs", "ci", "meta")


def _require(condition: bool, message: str) -> None:
    """Fail the test explicitly; bare asserts vanish under ``python -O``."""
    if not condition:
        pytest.fail(message)


def _load_workflow() -> dict[Any, Any]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    _require(isinstance(workflow, dict), "pr-body-lint.yml must be a mapping")
    return workflow


def _triggers(workflow: dict[Any, Any]) -> dict[Any, Any]:
    # PyYAML parses a bare `on:` key as boolean True.
    on = workflow.get("on", workflow.get(True, {}))
    _require(isinstance(on, dict), "workflow triggers must be a mapping")
    return on


def _load_contract() -> dict[str, Any]:
    _require(CONTRACT_FIXTURE.is_file(), f"missing fixture {CONTRACT_FIXTURE}")
    contract = json.loads(CONTRACT_FIXTURE.read_text(encoding="utf-8"))
    _require(isinstance(contract, dict), "contract fixture must be an object")
    return contract


def _cases(contract: dict[str, Any], *, merge_group: bool) -> list[dict[str, Any]]:
    return [c for c in contract["cases"] if c["is_merge_group"] is merge_group]


# --- Caller shape (the #16960 fix) -----------------------------------------
#
# UpstreamDrift is a PUBLIC repository and the Repository_Management reusable is
# private, so GitHub refuses the call before it creates a single job: run
# 50727653955 completed with jobs = 0 and no logs to read. `pull_request_target`
# is additionally restricted on public repos. The supported shape (Tools #6472,
# Runner_Dashboard #5203) is a vendored linter executed from the trusted BASE
# commit under a plain `pull_request` trigger. These tests pin that shape.

WORKFLOWS_DIR = WORKFLOW.parent
PRIVATE_RM_PATH = "D-sorganization/Repository_Management"
BASE_CHECKOUT_REF = "${{ github.event.pull_request.base.sha }}"
#: Modules the follow-up vendoring PR must add; the caller stays report-only
#: until they exist on the base branch, so their absence must be visible.
VENDORED_MODULES = ("shared_scripts.pr_closing_ref", "shared_scripts.pr_closes_check")
#: PR fields the caller hands to the vendored lint modules as data.
PR_DATA_ENV = ("PR_TITLE", "PR_BODY_JSON", "PR_LABELS_JSON", "PR_AUTHOR")


def _lint_job(workflow: dict[Any, Any]) -> dict[Any, Any]:
    job = workflow["jobs"]["lint"]
    _require(isinstance(job, dict), "lint job must be a mapping")
    return job


def _steps(job: dict[Any, Any]) -> list[dict[Any, Any]]:
    steps: list[Any] = job.get("steps") or []
    _require(bool(steps), "lint job must run steps, not a reusable call")
    return [s for s in steps if isinstance(s, dict)]


def _run_blocks(workflow: dict[Any, Any]) -> list[str]:
    blocks: list[str] = []
    for job in workflow["jobs"].values():
        for step in (job or {}).get("steps") or []:
            if isinstance(step, dict) and "run" in step:
                blocks.append(str(step["run"]))
    _require(bool(blocks), "every workflow must contain at least one run step")
    return blocks


def test_caller_does_not_reference_the_private_reusable_workflow() -> None:
    """A public repo cannot expand a private reusable; nothing may reference it."""
    _require(
        PRIVATE_RM_PATH not in WORKFLOW.read_text(encoding="utf-8"),
        f"caller must not name {PRIVATE_RM_PATH}: the call dies with zero jobs",
    )
    for job_id, job in _load_workflow()["jobs"].items():
        _require(
            "uses" not in job,
            f"job {job_id} must run steps locally, not call a reusable workflow",
        )


def test_caller_triggers_on_pull_request_never_pull_request_target() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    on = _triggers(_load_workflow())
    _require(
        "pull_request_target" not in text,
        "pull_request_target must be gone: it runs the base workflow copy against "
        "PR-head data and is restricted on public repositories",
    )
    _require(
        set(on["pull_request"]["types"])
        == {
            "opened",
            "edited",
            "synchronize",
            "reopened",
            "labeled",
            "unlabeled",
            "ready_for_review",
        },
        "waiver label changes and ready_for_review must re-lint",
    )


def test_pr_data_never_binds_a_logged_step_env_and_comes_from_the_event_path() -> None:
    """The PR body is untrusted text and must never reach the routine log.

    The runner prints every step's resolved ``env:`` block verbatim in its step
    preamble (measured in the #16960 run log), so binding title, body, labels or
    author there writes the whole body into the log. The caller therefore binds
    none of them; the vendored probe reads the pull-request fields from
    ``$GITHUB_EVENT_PATH`` -- the event-bound, read-only source -- and injects
    them into the module's process env at runtime, where nothing is logged. PR
    fields are also never interpolated into a ``run:`` command.
    """
    workflow = _load_workflow()
    for block in _run_blocks(workflow):
        _require(
            "${{" not in block,
            f"run block interpolates workflow context into a shell command: {block!r}",
        )
    for step in _steps(_lint_job(workflow)):
        if "run" not in step:
            continue
        env = step.get("env") or {}
        leaked = sorted(set(PR_DATA_ENV) & set(env))
        _require(
            not leaked,
            f"step {step.get('name')!r} binds PR payload in env:, which the runner "
            f"echoes into the log: {leaked}",
        )
    # The probe reaches the data the only approved way: the event-bound,
    # read-only path, never a logged env: binding.
    probe_text = PROBE_SCRIPT.read_text(encoding="utf-8")
    _require(
        "GITHUB_EVENT_PATH" in probe_text,
        "the probe must read PR data from the event-bound path",
    )
    _require(
        '"PR_BODY_JSON": json.dumps' in probe_text,
        "the probe must inject the event-bound body into the module's env",
    )


def test_caller_checks_out_only_the_trusted_base_revision() -> None:
    workflow = _load_workflow()
    text = WORKFLOW.read_text(encoding="utf-8")
    checkouts = [
        step
        for step in _steps(_lint_job(workflow))
        if "actions/checkout" in str(step.get("uses", ""))
    ]
    _require(len(checkouts) == 1, "the lint job needs exactly one checkout")
    with_args = checkouts[0].get("with") or {}
    _require(
        with_args.get("ref") == BASE_CHECKOUT_REF,
        "checkout must be pinned to the PR base sha, never the head",
    )
    _require(
        with_args.get("persist-credentials") is False,
        "checkout must not leave write credentials in the workspace",
    )
    _require(
        "head.sha" not in text and "github.head_ref" not in text,
        "the caller must never check out PR head code",
    )


def test_caller_is_read_only_and_hands_over_no_secrets() -> None:
    """The caller reads; it never writes and never receives a repository secret.

    The closing-reference lookup needs the read-only job token (`github.token`)
    to call `gh api` at all -- unauthenticated, the module can only report a
    lookup it never performed (#16960 review). That token is not a repository
    secret, it is scoped by these read-only permissions, and the runner masks it.
    """
    workflow = _load_workflow()
    permissions = workflow["permissions"]
    _require(
        permissions == {"contents": "read", "issues": "read", "pull-requests": "read"},
        "a vendored caller needs the three read scopes its validators use and "
        f"nothing else, got {permissions!r}",
    )
    _require(
        all(value == "read" for value in permissions.values()),
        f"every permission must be read-only, got {permissions!r}",
    )
    _require(
        "secrets." not in WORKFLOW.read_text(encoding="utf-8"),
        "report-only lint must not receive any repository secret",
    )


def test_only_the_closing_reference_probe_holds_the_token() -> None:
    """`gh api` needs the job token; no other step may carry it."""
    workflow = _load_workflow()
    holders = [
        (step.get("name"), (step.get("env") or {}).get("GH_TOKEN"))
        for step in _steps(_lint_job(workflow))
        if "GH_TOKEN" in (step.get("env") or {})
    ]
    _require(
        [name for name, _ in holders] == ["Report closing-reference validation"],
        f"only the closing-reference lookup calls gh, got {holders!r}",
    )
    _require(
        all(token == "${{ github.token }}" for _, token in holders),
        f"the lookup must use the read-only job token, got {holders!r}",
    )


def test_workflow_inventory_matches_permissions_token_and_outcomes() -> None:
    """WORKFLOWS.md must not describe an older posture than the workflow.

    Recomputed, not transcribed: permissions and the token holder come from
    the workflow YAML, the outcome vocabulary from the status layer itself,
    so a forged or stale inventory row cannot pass by matching a copy of
    itself (#16960 review).
    """
    inventory = (REPO_ROOT / ".github" / "WORKFLOWS.md").read_text(encoding="utf-8")
    section = inventory.split("**`pr-body-lint.yml`**", 1)[1].split(
        "**`anti-phantom-merge.yml`**", 1
    )[0]
    workflow = _load_workflow()
    permissions = workflow["permissions"]
    _require(
        all(value == "read" for value in permissions.values()),
        f"inventory check assumes read-only scopes, got {permissions!r}",
    )
    row = next(
        line for line in inventory.splitlines() if line.startswith("| pr-body-lint.yml")
    )
    expected_cell = "/".join(permissions) + ": read"
    _require(
        row.split("|")[4].strip() == expected_cell,
        f"inventory row must declare {expected_cell!r} from the workflow, "
        f"got {row.split('|')[4].strip()!r}",
    )
    for scope in permissions:
        _require(
            f"`{scope}: read`" in section or f"{scope}: read" in section,
            f"prose must name the {scope!r} read scope the workflow grants",
        )
    _require(
        "Read-only `contents` permission, no secrets" not in section,
        "stale prose claims a contents-only, token-free job",
    )
    flat_section = " ".join(section.split())
    _require(
        "closing-reference step" in flat_section and "job token" in flat_section,
        "prose must say only the closing-reference step receives the job token",
    )
    layer = _status_layer()
    missing = [o for o in layer.OUTCOME_SENTENCES if f"`{o}`" not in section]
    _require(
        not missing,
        f"inventory outcome vocabulary omits status-layer outcomes: {missing!r}",
    )


def test_absent_vendored_module_is_a_visible_skip_never_a_silent_pass() -> None:
    """Until the linter is vendored, the honest output is a warning, not a tick."""
    workflow = _load_workflow()
    blocks = _run_blocks(workflow)
    lint_runs = "\n".join(
        str(step["run"]) for step in _steps(_lint_job(workflow)) if "run" in step
    )
    for module in VENDORED_MODULES:
        _require(module in lint_runs, f"caller must run the vendored {module}")
    for block in blocks:
        # Only the vendored-module probes have skip branches; the runner
        # refusal is a different step and fails on purpose.
        if "exit 0" not in block or "unavailable" not in block:
            continue
        _require(
            "::warning::" in block and "$GITHUB_STEP_SUMMARY" in block,
            f"a skip branch must annotate and write a summary line: {block!r}",
        )


def test_caller_stays_report_only_like_enforce_closes_false() -> None:
    """Flipping the closes-link check to required is an owner-gated step (#16925).

    Report-only is about the *verdict*: no error annotation and no required
    check. It is not a promise that every path is green -- a probe fault or run
    failure ends on the measured non-zero status (#16960), while the expected
    skips (module not vendored, no interpreter) still exit 0.
    """
    workflow = _load_workflow()
    for block in _run_blocks(workflow):
        # The runner refusal is a configuration error that fails the job; the
        # validator probes are advisory and never raise an error annotation.
        if "outcome=" not in block:
            continue
        _require(
            "::error::" not in block,
            f"an advisory probe must not print an error annotation: {block!r}",
        )
        _require(
            "pr_body_lint_status" in block,
            f"a probe must run through the shared status layer, which owns "
            f"the exit status: {block!r}",
        )
    declared = [
        (step.get("env") or {})["ENFORCE_CLOSES"]
        for step in _steps(_lint_job(workflow))
        if "run" in step and "ENFORCE_CLOSES" in (step.get("env") or {})
    ]
    _require(bool(declared), "the caller must state ENFORCE_CLOSES explicitly")
    _require(
        all(str(value).lower() == "false" for value in declared),
        f"enforcement must stay off, got {declared}",
    )
    # Binding the flag to the recorded state: with no parser this repository can
    # actually run, required mode would only manufacture red checks.
    checkout = _load_contract()["validator_checkout"]
    vendored = all(
        (REPO_ROOT / "shared_scripts" / name).is_file()
        for name in ("pr_closing_ref.py", "pr_closes_check.py")
    )
    if not (checkout["parser_present_at_ref"] or vendored):
        _require(
            declared == ["false"] * len(declared),
            "no reachable parser: ENFORCE_CLOSES cannot be true yet",
        )


def test_merge_group_reports_a_no_op_success() -> None:
    """Merge-queue behaviour must stay unchanged: a job, not a zero-job run."""
    workflow = _load_workflow()
    on = _triggers(workflow)
    _require("merge_group" in on, "the check must still report inside the merge queue")
    noop_ids = [
        job_id
        for job_id, job in workflow["jobs"].items()
        if "merge_group" in str((job or {}).get("if", ""))
    ]
    _require(len(noop_ids) == 1, f"exactly one merge_group job expected: {noop_ids}")
    noop = workflow["jobs"][noop_ids[0]]
    _require(
        "timeout-minutes" in noop and int(noop["timeout-minutes"]) <= 1,
        "the no-op job must be cheap",
    )
    _require(
        not any(
            "actions/checkout" in str(step.get("uses", ""))
            for step in noop.get("steps") or []
        ),
        "merge_group has no PR body to lint, so it must not check anything out",
    )
    _require(
        "no-op success" in " ".join(str(s.get("run", "")) for s in noop["steps"]),
        "the merge_group job must announce that it is a no-op",
    )
    _require(
        "github.event_name == 'pull_request'" in str(_lint_job(workflow).get("if", "")),
        "the lint job must be gated to pull_request so merge_group never lints",
    )


def test_caller_passes_the_fleet_workflow_gates() -> None:
    """Reuse the repo's own gates instead of restating their rules here."""
    from scripts.ci.audit_workflow_cancellation_semantics import audit_workflow_file
    from scripts.fork_pr_runner_guard import find_violations
    from tests.ci.test_workflow_tee_pipefail import find_unsafe_tee_steps

    data = _load_workflow()
    _require(
        audit_workflow_file(WORKFLOW, data) == [],
        "cancel-in-progress must stay PR-scoped once merge_group is a trigger",
    )
    violations = [
        line for line in find_violations(WORKFLOWS_DIR) if WORKFLOW.name in line
    ]
    _require(
        violations == [],
        f"fork PRs must not reach a self-hosted runner: {violations}",
    )
    # #12963: under the implicit bash shell a `| tee` pipeline hides the
    # module's exit status, which would turn a crash into a green check.
    unsafe = find_unsafe_tee_steps(data)
    _require(unsafe == [], f"tee steps must run under pipefail: {unsafe}")


def test_contract_fixture_is_bound_to_its_recorded_source() -> None:
    provenance = _load_contract()["provenance"]
    _require(
        provenance["recorded_from_commit"] == RM_RECORDING_SHA,
        "re-record pr_closes_check_contract.json when the recorded source moves",
    )
    _require(
        provenance["parser_source_ref"] == RM_RECORDING_SHA,
        "fixture must be recorded from the parser at that commit",
    )
    # The replay proves source identity against this blob; a blank or short
    # value would silently switch that guard off.
    _require(len(_recorded_parser_blob()) == 40, "parser blob id must be pinned")


def test_contract_covers_positive_negative_and_waiver_verdicts() -> None:
    """The replay lane must exercise every verdict class, not only passes."""
    cases = {case["id"]: case["expected"] for case in _load_contract()["cases"]}
    positive = cases["feat_closes_passes"]
    negative = cases["feat_without_link_reports"]
    waiver = cases["fix_refs_with_waiver_passes"]
    _require(
        positive == {"passed": True, "applicable": True, "exempt": False},
        f"a Closes link must be a real positive verdict: {positive}",
    )
    _require(
        negative == {"passed": False, "applicable": True, "exempt": False},
        f"a feat PR with no link must be a real negative verdict: {negative}",
    )
    _require(
        waiver == {"passed": True, "applicable": True, "exempt": False},
        f"a labelled Refs-only PR must be a real waiver verdict: {waiver}",
    )


def test_closes_link_check_is_a_no_op_success_on_merge_group() -> None:
    cases = _cases(_load_contract(), merge_group=True)
    titles = {case["title"].split(":", 1)[0].split("(", 1)[0] for case in cases}
    _require({"feat", "fix"} <= titles, "merge_group cases must cover feat and fix")
    for case in cases:
        expected = case["expected"]
        _require(
            expected["passed"] is True and expected["applicable"] is False,
            f"merge_group case {case['id']} must pass without applying the check",
        )


@pytest.mark.parametrize("prefix", REQUIRED_EXEMPT_PREFIXES)
def test_exempt_prefix_prs_pass_without_a_closes_link(prefix: str) -> None:
    contract = _load_contract()
    _require(prefix in contract["exempt_prefixes"], f"{prefix}: is not exempt")
    cases = [
        case
        for case in _cases(contract, merge_group=False)
        if case["title"].startswith((f"{prefix}:", f"{prefix}("))
    ]
    _require(len(cases) >= 2, f"need bare and scoped {prefix}: cases")
    for case in cases:
        _require("#" not in case["body"], f"{case['id']} must carry no issue link")
        expected = case["expected"]
        _require(
            expected["passed"] is True and expected["exempt"] is True,
            f"{case['id']} must pass as exempt",
        )


def test_feat_fix_prs_without_closing_link_are_reported() -> None:
    # Guards against a fixture where every case trivially passes.
    failing = [
        case["id"]
        for case in _cases(_load_contract(), merge_group=False)
        if not case["expected"]["passed"]
    ]
    _require(
        {"feat_without_link_reports", "fix_refs_only_reports"} <= set(failing),
        f"feat/fix PRs without Closes must fail the parser; got {failing}",
    )


def test_contract_fixture_describes_the_vendored_caller() -> None:
    """The recorded guidance must match the caller that runs today.

    Review 6431147207 accepted the caller because its notes described what the
    pinned reusable really did. Once the reusable call is gone (#16960), any
    text that still tells this repository to re-pin a caller pin is stale and
    would send the next lane back down the zero-job path.
    """
    contract = _load_contract()
    fixture_text = CONTRACT_FIXTURE.read_text(encoding="utf-8").lower()
    workflow_text = WORKFLOW.read_text(encoding="utf-8").lower()
    _require(
        "re-pin this caller" not in fixture_text,
        "fixture still instructs a reusable re-pin this caller no longer has",
    )
    _require(
        "vendors" in contract["validator_checkout"]["note"],
        "fixture must point at the vendoring follow-up that makes #16925 real",
    )
    _require(
        "pull_request_target" not in workflow_text,
        "caller text must not describe pull_request_target behaviour",
    )


def test_contract_fixture_replays_against_pinned_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recompute the recorded verdicts against the parser at the pinned blob.

    Unsetting ``UD_RM_SOURCE`` skips; naming a checkout that is unusable, or
    that holds a different parser than the recorded blob, fails.
    """
    source = os.environ.get("UD_RM_SOURCE", "")
    if not source:
        pytest.skip("UD_RM_SOURCE not set; recorded fixture is the contract")
    contract = _load_contract()
    parser = _load_pinned_parser(Path(source), _recorded_parser_blob(), monkeypatch)
    _require(
        list(parser.EXEMPT_PREFIXES) == contract["exempt_prefixes"],
        "exempt prefixes drifted from the recorded fixture",
    )
    problems = _replay_mismatches(contract, parser.evaluate_closes_link)
    _require(
        not problems,
        f"recorded verdicts do not recompute at the pinned parser: {problems}",
    )


# --- Binding the replay to a recomputation (follow-up on 6431147207 finding 2)
#
# The fixture tests compare the record against itself, so the only thing that
# makes them evidence is the replay. Two measured gaps in it:
#   * with UD_RM_SOURCE set to a checkout that cannot satisfy the import, the
#     replay reported SKIPPED ("No module named 'shared_scripts.pr_closing_ref'")
#     exactly as it does when the variable is unset, so a broken gate read as
#     "not configured";
#   * the replay never checked which source it loaded. Appending one comment
#     line to the parser (blob 71519a39080f189af568c27463ab3d8df04f8942 instead
#     of the recorded 984f03e92251a048edc9b71f218ef1d59da938b0) still passed it,
#     so "replays against the pinned parser" verified nothing about pinnedness.
# The helpers below close both; their controls run without a checkout.


def _git_blob_sha(path: Path) -> str:
    """Return the git blob id of a file's exact bytes."""
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    # Git object ids are SHA-1 by definition. This value is only compared with
    # `git hash-object`, never used as a signature, so the Semgrep insecure-hash
    # rule is suppressed here deliberately.
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()  # nosemgrep


#: git blob ids of fixed bytes, cross-checked with `git hash-object --no-filters`.
#: The LF/CRLF pair is here because the guard is only useful if it is
#: byte-exact, and a Windows text-mode write silently produces the other one.
_BLOB_VECTORS = {
    b"": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    b"hello world\n": "3b18e512dba79e4c8300dd08aeb37f8e728b8dad",
    b"hello world\r\n": "f35d3e67b4cdad5ef058bec4a2ef955a98c4848a",
}


def _require_pinned_blob(module_file: Path, expected_blob: str) -> None:
    """Fail unless the file on disk is byte-identical to the recorded blob."""
    _require(bool(expected_blob), "fixture must record the pinned parser blob")
    actual = _git_blob_sha(module_file)
    _require(
        actual == expected_blob,
        f"replay loaded {module_file} at blob {actual}, not the recorded "
        f"pinned parser blob {expected_blob}",
    )


def _load_pinned_parser(
    root: Path,
    expected_blob: str,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Import the parser from a checkout and prove it is the recorded blob.

    A checkout that was named by UD_RM_SOURCE but cannot be used is a failure,
    not a skip; otherwise the gate cannot be told apart from "not configured".
    """
    monkeypatch.syspath_prepend(str(root))
    # UpstreamDrift ships its own shared_scripts package, which would answer
    # the import before the checkout is ever consulted.
    for name in [
        key
        for key in sys.modules
        if key == "shared_scripts" or key.startswith("shared_scripts.")
    ]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    importlib.invalidate_caches()
    try:
        module = importlib.import_module("shared_scripts.pr_closes_check")
    except ImportError as exc:
        pytest.fail(
            f"UD_RM_SOURCE={root} was set but shared_scripts.pr_closes_check "
            f"cannot be imported from it: {exc}"
        )
    module_file = Path(str(module.__file__ or ""))
    _require(module_file.is_file(), "loaded parser reports no readable source file")
    # The checkout must be the source, not this repository's own copy further
    # down sys.path: once shared_scripts is vendored here, an unusable named
    # checkout would otherwise import the local parser and read as usable.
    _require(
        root.resolve() in module_file.resolve().parents,
        f"UD_RM_SOURCE={root} was named but the parser came from {module_file}",
    )
    _require_pinned_blob(module_file, expected_blob)
    return module


def _recorded_parser_blob() -> str:
    blob = _load_contract()["provenance"]["parser_blob_sha"]
    _require(
        isinstance(blob, str)
        and len(blob) == 40
        and all(char in "0123456789abcdef" for char in blob.lower()),
        "parser_blob_sha must be a full git blob id",
    )
    return blob


def _replay_mismatches(
    contract: dict[str, Any],
    evaluate: Callable[..., Any],
) -> list[str]:
    """Recompute every recorded verdict; return the case ids that disagree."""
    problems: list[str] = []
    for case in contract["cases"]:
        verdict = evaluate(
            case["title"],
            case["body"],
            case["labels"],
            author=case["author"],
            is_merge_group=case["is_merge_group"],
        )
        actual = {
            "passed": verdict.passed,
            "applicable": verdict.applicable,
            "exempt": verdict.exempt,
        }
        if actual != case["expected"]:
            problems.append(case["id"])
    return problems


def _case_key(case: dict[str, Any]) -> tuple[Any, ...]:
    return (
        case["title"],
        case["body"],
        tuple(case["labels"]),
        case["author"],
        case["is_merge_group"],
    )


def _stub_parser(
    contract: dict[str, Any],
    *,
    flips: dict[str, dict[str, bool]] | None = None,
) -> Callable[..., Any]:
    """Stand in for the pinned parser, keyed on the recorded inputs."""
    verdicts: dict[tuple[Any, ...], dict[str, bool]] = {
        _case_key(case): dict(case["expected"]) for case in contract["cases"]
    }
    _require(
        len(verdicts) == len(contract["cases"]),
        "fixture case inputs must be unique or the stub hides a case",
    )
    for case in contract["cases"]:
        forged = (flips or {}).get(case["id"])
        if forged is not None:
            verdicts[_case_key(case)] = dict(forged)

    def evaluate(
        title: str,
        body: str,
        labels: Sequence[str],
        *,
        author: str = "",
        is_merge_group: bool = False,
    ) -> SimpleNamespace:
        key = (title, body, tuple(labels), author, is_merge_group)
        return SimpleNamespace(**verdicts[key])

    return evaluate


def test_git_blob_sha_matches_git(tmp_path: Path) -> None:
    for content, expected in _BLOB_VECTORS.items():
        vector = tmp_path / f"blob-{len(content)}"
        vector.write_bytes(content)
        _require(
            _git_blob_sha(vector) == expected,
            f"blob id for {content!r} must be {expected}",
        )


def test_pinned_blob_guard_rejects_a_forged_parser(tmp_path: Path) -> None:
    source = tmp_path / "pr_closes_check.py"
    source.write_bytes(b"EXEMPT_PREFIXES = ()\n")
    pinned = _git_blob_sha(source)
    _require_pinned_blob(source, pinned)
    source.write_bytes(b"EXEMPT_PREFIXES = ()\n# forged\n")
    with pytest.raises(pytest.fail.Exception):
        _require_pinned_blob(source, pinned)


def test_replay_detects_forged_recorded_verdicts() -> None:
    contract = _load_contract()
    _require(
        _replay_mismatches(contract, _stub_parser(contract)) == [],
        "a parser that agrees with the record must replay clean",
    )
    forged = {
        "exempt_ci_no_link": {"passed": False, "applicable": True, "exempt": False},
        "feat_without_link_reports": {
            "passed": True,
            "applicable": True,
            "exempt": False,
        },
    }
    _require(
        sorted(_replay_mismatches(contract, _stub_parser(contract, flips=forged)))
        == sorted(forged),
        "the replay must flag exactly the tampered cases",
    )

    def always_wrong(
        *_args: Any, **_kwargs: Any
    ) -> SimpleNamespace:  # every recorded verdict differs from these
        return SimpleNamespace(passed="x", applicable="x", exempt="x")

    _require(
        len(_replay_mismatches(contract, always_wrong)) == len(contract["cases"]),
        "the replay must visit every recorded case, not a subset",
    )


def test_ud_rm_source_without_the_parser_fails_instead_of_skipping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with pytest.raises(pytest.fail.Exception):
        _load_pinned_parser(tmp_path, _recorded_parser_blob(), monkeypatch)


# --- The vendored parser actually runs (review 6440551674) -------------------
#
# Every closes-link test above reads the recorded fixture or a fake module tree;
# none of them executes the parser this repository ships. The caller runs
# `shared_scripts.pr_closes_check` from the trusted base commit, so a checkout
# without that module reports the typed `absent_from_base` skip on every run and
# a feat/fix title never gets a verdict. These tests run the real status layer
# against the real vendored modules in this checkout: red while the modules are
# absent, green only when a title is actually evaluated.

#: The fake `gh` drives both calls pr_closing_ref makes: the REST issue lookup
#: and the GraphQL closing-reference confirmation. Behaviour comes from the
#: test's env so one script covers open, closed, and unrecognised targets.
FAKE_GH = '''#!/usr/bin/env python3
"""Answer pr_closing_ref's gh calls from FAKE_GH_* env values."""
import json
import os
import sys
from pathlib import Path

Path(__file__).with_name("answered").touch()
args = sys.argv[1:]
if not args or args[0] != "api":
    sys.exit(2)
rest = args[1:]
if rest and rest[0].startswith("repos/"):
    number = int(rest[0].rsplit("/", 1)[1])
    state = os.environ.get("FAKE_GH_ISSUE_STATE", "")
    if not state:
        print(json.dumps({"message": "Not Found", "status": "404"}))
        sys.exit(1)
    print(json.dumps({"number": number, "state": state}))
elif rest and rest[0] == "graphql":
    fields = {}
    for part in rest[1:]:
        if part.startswith(("owner=", "repo=", "number=")):
            key, value = part.split("=", 1)
            fields[key] = value
    repo = f"{fields['owner']}/{fields['repo']}"
    nodes = []
    if os.environ.get("FAKE_GH_RECOGNIZED") == "1":
        nodes = [
            {
                "number": int(os.environ["FAKE_GH_CLOSES_NUMBER"]),
                "repository": {"nameWithOwner": repo},
            }
        ]
    print(
        json.dumps(
            {
                "data": {
                    "repository": {
                        "pullRequest": {
                            "closingIssuesReferences": {"nodes": nodes}
                        }
                    }
                }
            }
        )
    )
else:
    sys.exit(2)
'''

#: A `gh` that exists but cannot reach GitHub, like an unauthenticated run.
UNREACHABLE_GH = """#!/usr/bin/env python3
import sys
from pathlib import Path

Path(__file__).with_name("answered").touch()
sys.exit("could not resolve host: api.github.com")
"""

#: Startup hook that runs the first fake `gh` on PATH with this interpreter.
#: Windows' `CreateProcess` cannot execute a shebang script and never reads
#: PATHEXT, so a bare `gh` would reach the host's real gh.exe there (#17007).
#: Hooking the test child keeps the vendored module byte-identical to its source.
GH_LAUNCHER = """import os
import subprocess
import sys
from pathlib import Path

_start = subprocess.Popen.__init__


def _start_fake_gh(self, args, *rest, **options):
    if isinstance(args, (list, tuple)) and args and args[0] == "gh":
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            script = Path(entry) / "gh"
            if script.is_file():
                args = [sys.executable, str(script), *args[1:]]
                break
    _start(self, args, *rest, **options)


subprocess.Popen.__init__ = _start_fake_gh
"""


def _real_event(
    path: Path,
    *,
    title: str,
    body: str,
    labels: Sequence[str] = (),
    author: str = "review-lane",
) -> Path:
    """Write a pull_request event payload the status layer accepts."""
    path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "title": title,
                    "body": body,
                    "labels": [{"name": label} for label in labels],
                    "user": {"login": author},
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def _run_real_probe(
    module: str,
    event: Path,
    tmp_path: Path,
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the status layer against this checkout's real vendored module."""
    env = dict(os.environ)
    env.update(
        {
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_REPOSITORY": "D-sorganization/UpstreamDrift",
            "PR_NUMBER": "16960",
            "ENFORCE_CLOSES": "false",
            "RUNNER_TEMP": str(tmp_path / "runner_temp"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "GITHUB_OUTPUT": str(tmp_path / "outputs.txt"),
        }
    )
    env.pop("IS_MERGE_GROUP", None)
    env.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-m", "scripts.ci.pr_body_lint_status", module],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _install_gh(bin_dir: Path, source: str) -> None:
    """Put ``source`` on disk as a `gh` every platform can find and run."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "gh"
    script.write_text(source, encoding="utf-8")
    script.chmod(0o755)
    # `shutil.which` needs a PATHEXT name on Windows to see that gh exists; the
    # launcher, not this file, is what runs the fake.
    (bin_dir / "gh.cmd").write_text("@exit /b 1\n", encoding="utf-8")
    (bin_dir / "sitecustomize.py").write_text(GH_LAUNCHER, encoding="utf-8")


def _fake_gh(bin_dir: Path) -> None:
    _install_gh(bin_dir, FAKE_GH)


def _unreachable_gh(bin_dir: Path) -> None:
    _install_gh(bin_dir, UNREACHABLE_GH)


def _gh_env(*bin_dirs: Path) -> dict[str, str]:
    """Child env whose `gh` is the first fake found along ``bin_dirs``."""
    search_path = os.pathsep.join(str(path) for path in bin_dirs)
    return {"PATH": search_path, "PYTHONPATH": str(bin_dirs[0])}


def _require_answered(bin_dir: Path) -> None:
    """A verdict only counts when the installed fake, not another gh, ran."""
    _require(
        (bin_dir / "answered").is_file(),
        f"the fake gh in {bin_dir} never ran, so this verdict is not its answer",
    )


@pytest.mark.parametrize(
    "title,body,labels,verdict",
    [
        pytest.param(
            "feat(ci): add a probe", "No issue link.", (), "report", id="feat-no-link"
        ),
        pytest.param(
            "fix: repair a probe", "Refs #16925", (), "report", id="fix-refs-only"
        ),
        pytest.param(
            "feat: add a probe", "Closes #16960", (), "pass", id="feat-closes"
        ),
        pytest.param(
            "fix: repair a probe",
            "Refs #16925",
            ("closes-waiver",),
            "pass",
            id="fix-refs-waiver",
        ),
        pytest.param("chore: housekeeping", "", (), "pass", id="chore-exempt"),
    ],
)
def test_the_vendored_closes_parser_evaluates_the_title(
    tmp_path: Path,
    title: str,
    body: str,
    labels: Sequence[str],
    verdict: str,
) -> None:
    """A real feat/fix title must get a real verdict, not an absent-base skip."""
    event = _real_event(tmp_path / "event.json", title=title, body=body, labels=labels)
    result = _run_real_probe("shared_scripts.pr_closes_check", event, tmp_path)
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"report-only must exit 0: {reported}{result.stderr}",
    )
    _require(
        "absent_from_base" not in reported,
        "shared_scripts.pr_closes_check must be vendored in this checkout, not "
        f"skipped as absent: {reported}",
    )
    _require(
        f"state=available outcome=ran verdict={verdict}" in reported,
        f"title {title!r} must yield verdict={verdict}: {reported}",
    )


@pytest.mark.parametrize(
    "issue_state,recognized,verdict",
    [
        pytest.param("open", "1", "pass", id="open-and-recognised"),
        pytest.param("closed", "1", "report", id="closed-target"),
        pytest.param("open", "0", "report", id="github-does-not-recognise-it"),
        pytest.param("", "1", "report", id="target-does-not-exist"),
    ],
)
def test_the_vendored_closing_ref_resolves_a_closes_link(
    tmp_path: Path,
    issue_state: str,
    recognized: str,
    verdict: str,
) -> None:
    """`Closes #N` is only a pass when the target resolves to an open issue."""
    event = _real_event(
        tmp_path / "event.json", title="feat: add a probe", body="Closes #16925"
    )
    bin_dir = tmp_path / "bin"
    _fake_gh(bin_dir)
    result = _run_real_probe(
        "shared_scripts.pr_closing_ref",
        event,
        tmp_path,
        extra_env={
            **_gh_env(bin_dir),
            "FAKE_GH_ISSUE_STATE": issue_state,
            "FAKE_GH_RECOGNIZED": recognized,
            "FAKE_GH_CLOSES_NUMBER": "16925",
        },
    )
    _require_answered(bin_dir)
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"report-only must exit 0: {reported}{result.stderr}",
    )
    _require(
        "absent_from_base" not in reported,
        "shared_scripts.pr_closing_ref must be vendored in this checkout, not "
        f"skipped as absent: {reported}",
    )
    _require(
        f"state=available outcome=ran verdict={verdict}" in reported,
        f"a Closes link to an issue (state={issue_state!r}, recognised={recognized}) "
        f"must yield verdict={verdict}: {reported}",
    )


def test_the_fake_gh_answers_where_the_os_cannot_execute_a_script(
    tmp_path: Path,
) -> None:
    """The fake must win even when process creation skips a shebang file (#17007).

    Windows' `CreateProcess` passes over an extension-less script and runs the
    next `gh` on `PATH`. Dropping the execute bits makes a POSIX host skip the
    file the same way, so this reproduces the Windows failure on Linux: a
    second `gh` that cannot reach GitHub answers in the fake's place.
    """
    event = _real_event(
        tmp_path / "event.json", title="feat: add a probe", body="Closes #16925"
    )
    fake, real = tmp_path / "bin", tmp_path / "real-gh"
    _fake_gh(fake)
    _unreachable_gh(real)
    (fake / "gh").chmod(0o644)
    result = _run_real_probe(
        "shared_scripts.pr_closing_ref",
        event,
        tmp_path,
        extra_env={
            **_gh_env(fake, real),
            "FAKE_GH_ISSUE_STATE": "open",
            "FAKE_GH_RECOGNIZED": "1",
            "FAKE_GH_CLOSES_NUMBER": "16925",
        },
    )
    _require(
        "state=available outcome=ran verdict=pass" in result.stdout,
        f"the fake gh was bypassed for another gh on PATH: {result.stdout}",
    )


def test_an_interrupted_lookup_is_typed_not_reported_as_a_negative(
    tmp_path: Path,
) -> None:
    """A lookup that never reached GitHub must not read as "the target is closed".

    Measured defect (review at `99d217a4`): the hosted runner bound no token, so
    `gh api` could not authenticate, `shared_scripts.pr_closing_ref` printed
    `REPORT: GitHub lookup failed; retry validation.` and exited 0, and the
    layer recorded `state=available outcome=ran verdict=report` -- the same
    record as a genuine negative, with the reason kept only in the detail file
    the cleanup step deletes. An unmeasured run gets its own outcome and its own
    non-zero status instead.
    """
    event = _real_event(
        tmp_path / "event.json", title="feat: add a probe", body="Closes #16925"
    )
    # A `gh` that exists but cannot reach GitHub: the unauthenticated hosted
    # runner's end state. (A runner without `gh` at all is a capability gap,
    # typed separately below, #17009.)
    bin_dir = tmp_path / "bin"
    _unreachable_gh(bin_dir)
    result = _run_real_probe(
        "shared_scripts.pr_closing_ref",
        event,
        tmp_path,
        extra_env=_gh_env(bin_dir),
    )
    _require_answered(bin_dir)
    reported = result.stdout
    _require(
        "validator=shared_scripts.pr_closing_ref state=unavailable "
        "outcome=lookup_unavailable verdict=unverified" in reported,
        f"an interrupted lookup must not be an available negative: {reported}",
    )
    _require(
        result.returncode == 3,
        f"an unmeasured run is a probe fault, not a verdict: {result.returncode} "
        f"{reported}{result.stderr}",
    )
    _require(
        "could not reach GitHub" in reported,
        f"the operator must be told GitHub was never queried: {reported}",
    )


def test_a_runner_without_gh_is_a_capability_skip_not_a_lookup_fault(
    tmp_path: Path,
) -> None:
    """No `gh` on the host is the same class of gap as no `python3` (#17009).

    The status layer could not tell "no gh on this host" from "GitHub
    unreachable" -- both arrive as the module retry marker -- so the missing
    CLI kept the report-only job red as `lookup_unavailable` while a missing
    interpreter was an expected skip. The layer now re-types the retry marker
    against the runner's capability, after the module ran: a runner that
    simply lacks `gh` measured nothing and is typed `no_gh_cli` at exit 0,
    while a `gh` that exists but cannot reach GitHub stays
    `lookup_unavailable` at exit 3 (pinned above).
    """
    event = _real_event(
        tmp_path / "event.json", title="feat: add a probe", body="Closes #16925"
    )
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    result = _run_real_probe(
        "shared_scripts.pr_closing_ref",
        event,
        tmp_path,
        extra_env={"PATH": str(empty_bin)},
    )
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"a capability gap must stay report-only, like no_interpreter: "
        f"{result.returncode} {reported}{result.stderr}",
    )
    _assert_only_outcome(reported, "no_gh_cli")
    _require(
        "lookup_unavailable" not in reported,
        f"a missing CLI must not be reported as a failed lookup: {reported}",
    )
    _require(
        "outcome=no_gh_cli" in _summary(tmp_path),
        "the capability skip must reach the job summary, not only the step log",
    )


def test_a_runner_without_gh_still_runs_the_parser_that_needs_none(
    tmp_path: Path,
) -> None:
    """The capability check is per validator: the closes parser never calls gh."""
    event = _real_event(tmp_path / "event.json", title="ci: housekeeping", body="")
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    result = _run_real_probe(
        "shared_scripts.pr_closes_check",
        event,
        tmp_path,
        extra_env={"PATH": str(empty_bin)},
    )
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"a report-only parser must still run: {reported}{result.stderr}",
    )
    _require(
        "state=available outcome=ran" in reported and "no_gh_cli" not in reported,
        f"a missing gh must not skip a validator that does not use it: {reported}",
    )


def test_a_runner_without_gh_still_measures_a_body_shape_verdict(
    tmp_path: Path,
) -> None:
    """A body-shape verdict never needs gh, so a missing CLI must not erase it.

    `shared_scripts.pr_closing_ref` answers a self-reference (like a
    multi-reference or cross-repo body) from the pull-request body alone; only
    a resolvable reference reaches the GitHub lookup. Gating on `gh` before the
    module ran turned that measured REPORT into "unverified" on exactly the
    runner #17009 is about (#17009 review B1).
    """
    event = _real_event(
        tmp_path / "event.json", title="feat: add a probe", body="Closes #16960"
    )
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    result = _run_real_probe(
        "shared_scripts.pr_closing_ref",
        event,
        tmp_path,
        extra_env={"PATH": str(empty_bin)},
    )
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"a body-shape verdict is report-only: {result.returncode} "
        f"{reported}{result.stderr}",
    )
    _require(
        "state=available outcome=ran" in reported and "no_gh_cli" not in reported,
        f"a missing gh must not discard a verdict the body alone can produce: "
        f"{reported}",
    )


def test_a_retry_marker_is_typed_by_the_runners_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same retry marker is a skip without the CLI and a fault with it.

    The re-typing happens after the module ran, so it consults the runner's
    capability at that moment: no `gh` at all is the expected skip (#17009),
    an existing `gh` that failed to reach GitHub stays exit 3.
    """
    layer = _status_layer()
    marker = "REPORT: GitHub lookup failed; retry validation.\n"
    monkeypatch.setattr(layer, "_missing_commands", lambda module: ["gh"])
    gap = layer._verdict_result("shared_scripts.pr_closing_ref", marker, "captured")
    _require(
        (gap.state, gap.outcome, gap.verdict, gap.exit_code)
        == ("unavailable", "no_gh_cli", "unverified", 0),
        f"a missing CLI is an expected skip: {gap}",
    )
    monkeypatch.setattr(layer, "_missing_commands", lambda module: [])
    fault = layer._verdict_result("shared_scripts.pr_closing_ref", marker, "captured")
    _require(
        (fault.state, fault.outcome, fault.verdict, fault.exit_code)
        == ("unavailable", "lookup_unavailable", "unverified", 3),
        f"an interrupted lookup stays a probe fault: {fault}",
    )


def test_a_fault_outcome_is_not_worded_as_a_skip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A red probe is a fault, not a skip; only exit 0 is a skip (#17009).

    The shared sentence footer said "this skip is not a pass" for every
    unavailable outcome, including the exit-3 ones -- a red step described as
    a skip. The wording now follows the exit semantics: an expected skip says
    so, a non-zero fault says it is a fault.
    """
    layer = _status_layer()
    detail = tmp_path / "shared_scripts.pr_closing_ref.detail.log"
    skipped = layer.ProbeResult(
        "shared_scripts.pr_closing_ref",
        "unavailable",
        "absent_from_base",
        "unverified",
        0,
        "the base commit has neither the module nor its package",
    )
    _require(layer._report(skipped, detail) == 0, "an expected skip exits 0")
    skip_text = capsys.readouterr().out
    _require("skip" in skip_text, f"an exit-0 gap is a skip: {skip_text}")

    faulted = layer.ProbeResult(
        "shared_scripts.pr_closing_ref",
        "unavailable",
        "lookup_unavailable",
        "unverified",
        3,
        "the lookup was interrupted",
    )
    _require(layer._report(faulted, detail) == 3, "a probe fault exits 3")
    fault_text = capsys.readouterr().out
    _require(
        "skip" not in fault_text,
        f"an exit-3 outcome must not be worded as a skip: {fault_text}",
    )
    _require(
        "not a pass" in fault_text,
        f"the fault wording must still say it is not a pass: {fault_text}",
    )


# --- Runner routing: explicit hosted opt-in ---------------------------------
#
# Hosted execution is a deliberate opt-in (#16993 decision shape): only
# `CI_RUNNER_MODE=hosted` on a public repository may select ubuntu-latest.
# An unset, unknown or `local` mode -- or any private repository -- must stay on
# the fleet. These tests evaluate the workflow's own `runs-on` expressions for
# each branch instead of matching their text, so a reordered, negated or
# dropped arm cannot pass by looking familiar.

RUNNER_JOBS = ("lint", "merge-group-noop")
HOSTED = "ubuntu-latest"
FLEET = "d-sorg-fleet-docker"


def _runs_on(workflow: dict[Any, Any], job_id: str) -> str:
    value = workflow["jobs"][job_id].get("runs-on")
    _require(
        isinstance(value, str) and value.strip().startswith("${{"),
        f"{job_id}: expected one routing expression, got {value!r}",
    )
    return value


def _truthy(value: Any) -> bool:
    """GitHub truthiness: false, null, 0, '' and NaN are false, the rest true."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0 and value == value
    return True


def _equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return left == right


_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<string>'(?:[^']|'')*')"
    r"|(?P<operator>\|\||&&|==|!=|!|\(|\))"
    r"|(?P<path>[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*)"
    r")"
)


def _tokens(expression: str) -> list[str]:
    body = expression.strip()
    _require(
        body.startswith("${{") and body.endswith("}}"),
        f"not a workflow expression: {expression!r}",
    )
    body = body[3:-2]
    tokens: list[str] = []
    position = 0
    while position < len(body) and body[position:].strip():
        match = _TOKEN.match(body, position)
        if match is None:
            raise ValueError(f"unsupported token at {body[position:]!r}")
        tokens.append(match.group(match.lastgroup or 0))
        position = match.end()
    _require(bool(tokens), "selector expression has no tokens")
    return tokens


class _Selector:
    """Evaluate the GitHub expression subset used by `runs-on` selectors.

    GitHub's boolean operators return their operands, not a boolean, which is
    what makes the trailing ``&& 'ubuntu-latest' || 'd-sorg-fleet-docker'``
    fallback work; this evaluator keeps those value semantics.
    """

    def __init__(self, expression: str, context: dict[str, Any]) -> None:
        self._tokens = _tokens(expression)
        self._position = 0
        self._context = context

    def evaluate(self) -> Any:
        value = self._or()
        _require(
            self._position == len(self._tokens),
            f"trailing tokens in selector: {self._tokens[self._position :]!r}",
        )
        return value

    def _peek(self) -> str | None:
        if self._position == len(self._tokens):
            return None
        return self._tokens[self._position]

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected end of selector expression")
        self._position += 1
        return token

    def _or(self) -> Any:
        value = self._and()
        while self._peek() == "||":
            self._take()
            right = self._and()
            value = value if _truthy(value) else right
        return value

    def _and(self) -> Any:
        value = self._comparison()
        while self._peek() == "&&":
            self._take()
            right = self._comparison()
            value = right if _truthy(value) else value
        return value

    def _comparison(self) -> Any:
        value = self._unary()
        while self._peek() in ("==", "!="):
            operator = self._take()
            right = self._unary()
            equal = _equal(value, right)
            value = equal if operator == "==" else not equal
        return value

    def _unary(self) -> Any:
        if self._peek() == "!":
            self._take()
            return not _truthy(self._unary())
        return self._primary()

    def _primary(self) -> Any:
        token = self._take()
        if token == "(":
            value = self._or()
            _require(self._take() == ")", "unbalanced parenthesis in selector")
            return value
        if token.startswith("'"):
            return token[1:-1].replace("''", "'")
        return self._resolve(token)

    def _resolve(self, path: str) -> Any:
        value: Any = self._context
        for part in path.split("."):
            if not isinstance(value, dict) or part not in value:
                return None
            value = value[part]
        return value


def _selected_runner(expression: str, *, private: bool, mode: str | None) -> Any:
    context = {
        "github": {"event": {"repository": {"private": private}}},
        "vars": {} if mode is None else {"CI_RUNNER_MODE": mode},
    }
    return _Selector(expression, context).evaluate()


ROUTING_CASES = [
    # Hosted is reachable only by an explicit opt-in on a public repository.
    pytest.param(False, "hosted", HOSTED, id="public-hosted"),
    pytest.param(False, None, FLEET, id="public-unset"),
    pytest.param(False, "", FLEET, id="public-empty"),
    pytest.param(False, "local", FLEET, id="public-local"),
    pytest.param(False, "public", FLEET, id="public-mode-public"),
    pytest.param(False, "unknown", FLEET, id="public-unknown"),
    pytest.param(True, "hosted", FLEET, id="private-hosted"),
    pytest.param(True, None, FLEET, id="private-unset"),
]


@pytest.mark.parametrize("job_id", RUNNER_JOBS)
@pytest.mark.parametrize("private, mode, expected", ROUTING_CASES)
def test_runner_selection_is_an_explicit_hosted_opt_in(
    job_id: str,
    private: bool,
    mode: str | None,
    expected: str,
) -> None:
    _require(
        _selected_runner(_runs_on(_load_workflow(), job_id), private=private, mode=mode)
        == expected,
        f"{job_id}: private={private} CI_RUNNER_MODE={mode!r} must select {expected}",
    )


def test_both_jobs_share_one_runner_decision() -> None:
    workflow = _load_workflow()
    _require(
        _runs_on(workflow, "lint") == _runs_on(workflow, "merge-group-noop"),
        "the lint and merge_group no-op jobs must not drift apart",
    )


def test_selector_evaluator_implements_github_value_semantics() -> None:
    """The evaluator must behave like GitHub, or the routing tests prove nothing."""
    context = {
        "github": {"event": {"repository": {"private": False}}},
        "vars": {"CI_RUNNER_MODE": "local"},
    }
    cases = {
        "${{ 'a' || 'b' }}": "a",
        "${{ '' || 'b' }}": "b",
        "${{ 'a' && 'b' }}": "b",
        "${{ '' && 'b' }}": "",
        "${{ !github.event.repository.private && 'a' || 'b' }}": "a",
        "${{ vars.CI_RUNNER_MODE == 'hosted' && 'a' || 'b' }}": "b",
        "${{ (github.event.repository.private || vars.CI_RUNNER_MODE == 'local') && 'a' || 'b' }}": "a",
        "${{ vars.MISSING == 'hosted' && 'a' || 'b' }}": "b",
    }
    for expression, expected in cases.items():
        _require(
            _Selector(expression, context).evaluate() == expected,
            f"{expression} must evaluate to {expected!r}",
        )


# --- Executing the caller's own shell ---------------------------------------
#
# The guards below run the workflow's step bodies with the same interpreter
# invocation GitHub uses for `shell: bash`, so they measure what the runner does
# instead of what a regular expression hopes the YAML says.


def _select_bash() -> str | None:
    """Pick a bash that can open host paths.

    On Windows, ``shutil.which("bash")`` commonly resolves to the WSL stub
    (``C:\\Windows\\System32\\bash.exe``), which cannot open a Windows path
    such as ``D:/.../step.sh`` — every step-body test then fails with
    "No such file or directory" for a file that exists. Git Bash (MSYS)
    handles host paths, so prefer the bash shipped beside ``git`` there.
    """
    if sys.platform == "win32":
        git = shutil.which("git")
        if git is not None:
            candidate = Path(git).resolve().parent.parent / "bin" / "bash.exe"
            if candidate.is_file():
                return str(candidate)
    return shutil.which("bash")


BASH = _select_bash()


def _step_body(workflow: dict[Any, Any], job_id: str, step_name: str) -> str:
    """Return one named bash run body, or fail; no silent text fallback."""
    for step in _steps(workflow["jobs"][job_id]):
        if step.get("name") != step_name:
            continue
        body = step.get("run")
        _require(
            isinstance(body, str) and bool(body.strip()),
            f"{job_id}/{step_name} must be a run step with a body",
        )
        _require(
            str(step.get("shell")) == "bash",
            f"{job_id}/{step_name} must declare shell: bash",
        )
        return str(body)
    pytest.fail(f"job {job_id!r} has no step named {step_name!r}")


def _run_step_body(
    body: str,
    workdir: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    """Run one step body exactly as a GitHub runner would."""
    if BASH is None:
        pytest.skip("bash is unavailable on this host; the step body is a bash script")
    script = workdir / "step.sh"
    script.write_text(body, encoding="utf-8")
    child_env = dict(os.environ)
    child_env["PATH"] = os.pathsep.join(
        [str(Path(sys.executable).parent), child_env.get("PATH", "")]
    )
    child_env["GITHUB_STEP_SUMMARY"] = str(workdir / "summary.md")
    child_env["GITHUB_OUTPUT"] = str(workdir / "outputs.txt")
    child_env["RUNNER_TEMP"] = str(workdir / "runner_temp")
    child_env["GITHUB_REPOSITORY"] = "D-sorganization/UpstreamDrift"
    child_env["PR_NUMBER"] = "16960"
    # PR fields reach the module through the event-bound, read-only path, not a
    # step env: binding that the runner prints verbatim in its preamble. The
    # harness writes a default event file so the mechanism is always exercised;
    # a case may override GITHUB_EVENT_PATH with its own canary payload.
    default_event = workdir / "event.json"
    default_event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "title": "ci(pr-body): contract",
                    "body": "Refs #16925",
                    "labels": [],
                    "user": {"login": "contract-bot"},
                }
            }
        ),
        encoding="utf-8",
    )
    child_env["GITHUB_EVENT_PATH"] = str(default_event)
    child_env.update(env)
    return subprocess.run(
        [BASH, "--noprofile", "--norc", "-eo", "pipefail", str(script)],
        cwd=str(workdir),
        env=child_env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _summary(workdir: Path) -> str:
    summary = workdir / "summary.md"
    return summary.read_text(encoding="utf-8") if summary.is_file() else ""


def _outputs(workdir: Path) -> str:
    """The machine-readable step outputs a caller branches on."""
    outputs = workdir / "outputs.txt"
    return outputs.read_text(encoding="utf-8") if outputs.is_file() else ""


def _detail(workdir: Path, module: str) -> str:
    """The local-only detail file; never part of the routine log."""
    detail = workdir / "runner_temp" / "pr-body-lint" / f"{module}.detail.log"
    return detail.read_text(encoding="utf-8") if detail.is_file() else ""


# --- Five probe states, five messages ---------------------------------------
#
# The caller used to write, for each vendored module:
#
#     if ! python3 -c "import shared_scripts.pr_closing_ref" 2>/dev/null; then
#       echo "::warning::... is not on the base branch yet; report-only skip"
#
# One branch covered states that need different responses. Splitting the file,
# interpreter, resolution and execution guards made four messages, but one of
# them still told three stories (#16960 review):
#
# * the base module file is genuinely absent -- expected, documented skip;
# * the base module is on the base commit and raises while importing -- a real
#   defect in that module, which someone has to fix;
# * a dependency of the base module is missing -- an environment fault on the
#   runner, which someone has to provision.
#
# A reader could not tell which happened and neither could the code, so a broken
# import kept being reported as "not present" and ignored. Each state now owns a
# typed outcome token and its own sentence, and the tests below pin the
# exclusivity of that mapping: exactly one outcome per run, the underlying error
# attached, and a healthy module that reports no outcome at all.

MODULE_STEP_NAMES = {
    "shared_scripts.pr_closing_ref": "Report closing-reference validation",
    "shared_scripts.pr_closes_check": "Report closes-link check (feat/fix PRs)",
}
ABSENT_FROM_BASE = "is not on the base commit"
NOT_IMPORTABLE = "cannot be found as an installed module"
NO_INTERPRETER = "no python3 interpreter is available"
NO_GH_CLI = "requires the gh CLI"
MISSING_DEPENDENCY = "a dependency it imports is missing from this runner"
RAISED_ON_IMPORT = "raised on import"
RAISED_AT_RUNTIME = "raised while running"
NO_VERDICT_DATA = "finished without producing any verdict output"
UNKNOWN_VERDICT = "an unrecognised run is not a pass"
EVENT_INVALID = "not a usable pull_request event"
EVENT_MISSING = "event payload path is not set"
EVENT_UNREADABLE = "could not be read from its path"
SYSTEM_EXIT_PAYLOAD = "non-integer payload"
PROBE_DEFECT = "status layer itself faulted"

#: outcome token -> the phrase that must carry it. Every probe message names
#: exactly one; two in one message is a state conflated again, and none is the
#: happy path where the vendored lint actually ran. ``no_verdict_data`` is the
#: honest answer for a module that ran clean but emitted nothing to read a
#: verdict from -- a silent run is typed unavailable, never a pass.
PROBE_OUTCOMES = {
    "absent_from_base": ABSENT_FROM_BASE,
    "no_interpreter": NO_INTERPRETER,
    "no_gh_cli": NO_GH_CLI,
    "unresolved_module": NOT_IMPORTABLE,
    "missing_dependency": MISSING_DEPENDENCY,
    "import_defect": RAISED_ON_IMPORT,
    "runtime_defect": RAISED_AT_RUNTIME,
    "no_verdict_data": NO_VERDICT_DATA,
    "unknown_verdict": UNKNOWN_VERDICT,
    "event_invalid": EVENT_INVALID,
    "event_missing": EVENT_MISSING,
    "event_unreadable": EVENT_UNREADABLE,
    "module_system_exit": SYSTEM_EXIT_PAYLOAD,
    "probe_defect": PROBE_DEFECT,
}


def _assert_only_outcome(reported: str, expected: str) -> None:
    """Pin one probe run to exactly one typed outcome."""
    _require(
        expected in PROBE_OUTCOMES,
        f"{expected!r} is not an outcome the tests know",
    )
    _require(
        f"outcome={expected}" in reported,
        f"the probe must tag the run outcome={expected}: {reported}",
    )
    _require(
        PROBE_OUTCOMES[expected] in reported,
        f"outcome={expected} must say {PROBE_OUTCOMES[expected]!r}: {reported}",
    )
    # One verdict per readiness state: a module that could not run is
    # unverified, never a pass.
    _require(
        "state=unavailable" in reported and "verdict=unverified" in reported,
        f"outcome={expected} must report state=unavailable verdict=unverified: "
        f"{reported}",
    )
    _require(
        "policy=report_only" in reported,
        f"the policy warning must stay a separate fact: {reported}",
    )
    for other, phrase in PROBE_OUTCOMES.items():
        if other == expected:
            continue
        _require(
            f"outcome={other}" not in reported and phrase not in reported,
            f"outcome={expected} must not also claim {other!r}: {reported}",
        )


def _assert_no_outcome(reported: str) -> None:
    """A module that ran cleanly must not be talked about as skipped at all."""
    for outcome, phrase in PROBE_OUTCOMES.items():
        _require(
            f"outcome={outcome}" not in reported and phrase not in reported,
            f"a healthy module must not claim {outcome!r}: {reported}",
        )
    _require(
        "state=available" in reported and "verdict=pass" in reported,
        f"a healthy module must report state=available verdict=pass: {reported}",
    )


def _fake_base_tree(
    workdir: Path,
    module: str,
    source: str | None,
    *,
    init_source: str = "",
    probe: bool = True,
) -> None:
    """Lay out the checked-out base tree the step expects.

    ``init_source`` replaces the package ``__init__.py``; ``__path__ = []`` makes
    the package exist while the module inside it cannot be located, which is the
    state the step must report as its own. ``PYTHONSAFEPATH`` was not used: the
    interpreter on the fleet runner still prepends the working directory, so the
    fixture would not reproduce there.
    """
    package = workdir / "shared_scripts"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(init_source, encoding="utf-8")
    if source is not None:
        (package / f"{module.rpartition('.')[2]}.py").write_text(
            source, encoding="utf-8"
        )
    # The step runs the shared layer by module name, so the fake base tree
    # carries it exactly as the trusted checkout would. ``probe=False`` models
    # the pull request that introduces the layer: its base commit predates it.
    if not probe:
        return
    for relative in ("scripts/__init__.py", "scripts/ci/__init__.py"):
        marker = workdir / relative
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("", encoding="utf-8")
    probe_path = workdir / "scripts" / "ci" / "pr_body_lint_status.py"
    probe_path.write_bytes(PROBE_SCRIPT.read_bytes())


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
def test_a_missing_base_file_says_the_base_file_is_missing(
    tmp_path: Path,
    module: str,
    step_name: str,
) -> None:
    _fake_base_tree(tmp_path, module, None)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"an absent module must stay report-only: {reported}{result.stderr}",
    )
    _require(
        module in reported,
        f"the absent-file branch must name the module: {reported}",
    )
    _assert_only_outcome(reported, "absent_from_base")
    _require(
        "outcome=absent_from_base" in _summary(tmp_path)
        and "verdict=unverified" in _summary(tmp_path),
        "the skip must reach the job summary as unavailable/unverified",
    )
    _require(
        "validator_state=unavailable" in _outputs(tmp_path)
        and "validator_verdict=unverified" in _outputs(tmp_path),
        "a caller must be able to branch on the unavailable state",
    )


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
def test_an_absent_shared_layer_is_a_visible_skip_not_a_crash(
    tmp_path: Path,
    module: str,
    step_name: str,
) -> None:
    """The PR that introduces the layer runs before it is on its base commit."""
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n', probe=False)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"the bootstrap gap must stay report-only: {reported}{result.stderr}",
    )
    _require(
        "outcome=absent_from_base" in reported and module in reported,
        f"the bootstrap skip must be typed and name the module: {reported}",
    )
    _require(
        "PASS:" not in reported and "verdict=pass" not in reported,
        f"the module must not be promoted when the layer is absent: {reported}",
    )


#: A module file is on the base commit and the import system still cannot
#: resolve it: the package exists but hides the module, or the exception names
#: the target's own ancestry. This is neither an absent base file nor a module
#: that raised, and it is specifically not a dependency gap -- the name in the
#: exception is what separates the two.
NOT_IMPORTABLE_FIXTURES = [
    pytest.param("__path__ = []\n", "no module spec", id="empty-package-path"),
    pytest.param(
        "raise ModuleNotFoundError("
        "\"No module named 'shared_scripts'\", name='shared_scripts')\n",
        "ModuleNotFoundError",
        id="package-itself-unresolvable",
    ),
]


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
@pytest.mark.parametrize("init_source,fingerprint", NOT_IMPORTABLE_FIXTURES)
def test_a_module_that_cannot_be_imported_says_so(
    tmp_path: Path,
    module: str,
    step_name: str,
    init_source: str,
    fingerprint: str,
) -> None:
    """On disk, but not importable as an installed module: not a missing file."""
    _fake_base_tree(
        tmp_path,
        module,
        'print("MODULE RAN")\n',
        init_source=init_source,
    )
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    reported = result.stdout
    # Report-only describes the verdict, not the exit: a module that cannot be
    # imported is a non-zero run, never a green skip (#16960).
    _require(
        result.returncode != 0,
        f"an unimportable module must not exit 0: {reported}{result.stderr}",
    )
    _assert_only_outcome(reported, "unresolved_module")
    _require(module in reported, f"the marker must name the module: {reported}")
    _require(
        fingerprint not in reported,
        f"the raw resolution failure must stay out of the routine log: {reported}",
    )
    _require(
        fingerprint in _detail(tmp_path, module),
        f"the underlying resolution failure {fingerprint!r} must be kept locally: "
        f"{_detail(tmp_path, module)}",
    )


#: A dependency of the base module is what is absent here. The exception family
#: is the same one a broken module raises, so the probe has to read the missing
#: name to keep an environment fault out of the defect message. It surfaces on
#: two paths: the module body imports it, or the package import does.
MISSING_DEPENDENCY_CASES = [
    pytest.param(
        "import a_dependency_that_is_not_installed\n",
        "",
        "a_dependency_that_is_not_installed",
        id="module-body-imports-it",
    ),
    pytest.param(
        'print("MODULE RAN")\n',
        "raise ModuleNotFoundError("
        "\"No module named 'shared_scripts.native_dependency'\", "
        "name='shared_scripts.native_dependency')\n",
        "shared_scripts.native_dependency",
        id="package-imports-it",
    ),
]


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
@pytest.mark.parametrize("source,init_source,fingerprint", MISSING_DEPENDENCY_CASES)
def test_a_missing_dependency_is_an_environment_fault_not_a_defect(
    tmp_path: Path,
    module: str,
    step_name: str,
    source: str,
    init_source: str,
    fingerprint: str,
) -> None:
    """Story three: the runner is missing something; the module is not broken."""
    _fake_base_tree(tmp_path, module, source, init_source=init_source)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    reported = result.stdout
    # An environment fault is still not a pass: the run exits non-zero while the
    # verdict stays advisory (#16960).
    _require(
        result.returncode != 0,
        f"a missing dependency must not exit 0: {reported}{result.stderr}",
    )
    _assert_only_outcome(reported, "missing_dependency")
    _require(module in reported, f"the marker must name the module: {reported}")
    _require(
        fingerprint not in reported,
        f"the raw dependency name must stay out of the routine log: {reported}",
    )
    _require(
        fingerprint in _detail(tmp_path, module),
        f"the missing dependency {fingerprint!r} must be kept locally",
    )
    _require(
        "outcome=missing_dependency" in _summary(tmp_path),
        "the environment fault must reach the job summary, not only the step log",
    )


#: The base module is on the base commit and its own code is what fails. That is
#: a defect to fix, so it must never share a line with the expected skip. An
#: import defect is the package refusing to load (or unparsable source); a
#: runtime defect is code that loaded and then raised. They are different
#: states with different exit codes.
IMPORT_DEFECT_FIXTURES = [
    pytest.param(
        'raise RuntimeError("boom at import")\n',
        'print("PASS: never reached")\n',
        "RuntimeError: boom at import",
        id="package-raises",
    ),
    pytest.param("", "def broken(\n", "SyntaxError", id="unparsable-source"),
]


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
@pytest.mark.parametrize("init_source,source,fingerprint", IMPORT_DEFECT_FIXTURES)
def test_a_module_that_raises_on_import_says_that_instead(
    tmp_path: Path,
    module: str,
    step_name: str,
    init_source: str,
    source: str,
    fingerprint: str,
) -> None:
    """A crashing module is breakage; it must never read as "not vendored yet"."""
    _fake_base_tree(tmp_path, module, source, init_source=init_source)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    reported = result.stdout
    # A crashing module is a fault: non-zero run, advisory verdict (#16960).
    # The exit code is part of the contract, not only the message.
    _require(
        result.returncode == 3,
        f"an import-time crash must exit 3: {result.returncode} "
        f"{reported}{result.stderr}",
    )
    _assert_only_outcome(reported, "import_defect")
    _require(
        fingerprint not in reported,
        f"the underlying error must stay out of the routine log: {reported}",
    )
    _require(
        fingerprint in _detail(tmp_path, module),
        f"the underlying error {fingerprint!r} must be kept locally",
    )


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
def test_a_module_that_raises_at_runtime_is_a_distinct_nonzero_state(
    tmp_path: Path,
    module: str,
    step_name: str,
) -> None:
    """Loaded, then raised: a runtime defect, not an import defect and not a pass."""
    _fake_base_tree(tmp_path, module, 'raise RuntimeError("boom at runtime")\n')
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    reported = result.stdout
    _require(
        result.returncode == 5,
        f"a runtime crash must exit 5: {result.returncode} {reported}{result.stderr}",
    )
    _assert_only_outcome(reported, "runtime_defect")
    _require(
        "RuntimeError: boom at runtime" not in reported,
        f"the raw runtime error must stay out of the routine log: {reported}",
    )
    _require(
        "RuntimeError: boom at runtime" in _detail(tmp_path, module),
        "the runtime error must be kept locally",
    )


#: Positive controls. The new strictness must not be satisfiable by refusing
#: everything: a module that imports cleanly -- with and without a resolvable
#: dependency of its own -- runs, and the probe stays silent about it.
HEALTHY_SOURCES = [
    pytest.param('print("PASS: MODULE RAN")\n', id="no-imports"),
    pytest.param(
        'import json\n\nprint("PASS: MODULE RAN", json.dumps({"verdict": "ok"}))\n',
        id="resolvable-dependency",
    ),
]


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
@pytest.mark.parametrize("source", HEALTHY_SOURCES)
def test_a_working_module_runs_and_reports_no_skip(
    tmp_path: Path,
    module: str,
    step_name: str,
    source: str,
) -> None:
    """The happy path: the vendored lint runs and nothing is swallowed."""
    _fake_base_tree(tmp_path, module, source)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 0,
        f"the vendored module must run clean: {result.stdout}{result.stderr}",
    )
    _require(
        "state=available" in result.stdout and "verdict=pass" in result.stdout,
        f"a working module's verdict data must read available/pass: {result.stdout}",
    )
    # The module ran and produced verdict data, so the record is a verdict -- but
    # the module's raw output is payload and must be redacted from the log and
    # the summary, kept only in the runner-local detail file (#16960).
    _require(
        "MODULE RAN" not in result.stdout,
        f"the module's raw stdout must not reach the routine log: {result.stdout}",
    )
    _require(
        "MODULE RAN" not in _summary(tmp_path),
        f"the module's raw stdout must not reach the job summary: {_summary(tmp_path)}",
    )
    _require(
        "MODULE RAN" in _detail(tmp_path, module),
        "the raw module output must be kept in the runner-local detail file",
    )
    # A stable, module-qualified identifier replaces the runner-local path.
    _require(
        "detail_ref=" in result.stdout,
        f"the record must name a stable detail_ref: {result.stdout}",
    )
    _require(
        str(tmp_path) not in result.stdout and "/pr-body-lint/" not in result.stdout,
        f"the runner-local absolute path must not reach the log: {result.stdout}",
    )
    warnings = [line for line in result.stdout.splitlines() if "::warning::" in line]
    _require(
        all("policy=report_only" in line for line in warnings),
        f"a working module may only carry the policy warning: {warnings}",
    )
    _assert_no_outcome(result.stdout)


def test_a_module_with_no_verdict_output_is_unavailable_not_a_pass(
    tmp_path: Path,
) -> None:
    """A silent clean run carries no verdict data, so it is never a pass."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, "result = 1 + 1\n")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    # A silent run produced no verdict, so it is a non-zero run (#16960).
    _require(
        result.returncode != 0,
        f"a silent module must not exit 0: {result.stdout}{result.stderr}",
    )
    _require(
        "state=available" not in result.stdout,
        f"a module with no verdict data must not read available: {result.stdout}",
    )
    _assert_only_outcome(result.stdout, "no_verdict_data")


def _record_line(reported: str) -> str:
    """The one terminal record a probe run is allowed to print."""
    lines = [
        line for line in reported.splitlines() if "pr-body-lint validator=" in line
    ]
    _require(len(lines) == 1, f"exactly one terminal record expected: {lines}")
    return lines[0]


#: Every way a base module can fail to import, with the outcome the record must
#: carry for it. The status is the same for all three: a fault is a non-zero
#: run, never a green skip (#16960).
IMPORT_FAULTS = [
    pytest.param(
        "__path__ = []\n",
        'print("MODULE RAN")\n',
        "unresolved_module",
        id="unresolved-module",
    ),
    pytest.param(
        "",
        "import a_dependency_that_is_not_installed\n",
        "missing_dependency",
        id="missing-dependency",
    ),
    pytest.param(
        "",
        'raise RuntimeError("boom")\n',
        "runtime_defect",
        id="runtime-defect",
    ),
]


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
@pytest.mark.parametrize("init_source,source,outcome", IMPORT_FAULTS)
def test_an_import_fault_is_never_exit_zero(
    tmp_path: Path,
    module: str,
    step_name: str,
    init_source: str,
    source: str,
    outcome: str,
) -> None:
    """A module that cannot be imported is unavailable and the run is not green.

    The record already said ``unavailable``, but the probe answered ``finish``
    with ``SystemExit(0)`` and the shell ended on that status: an import fault
    exited 0. A record is not a pass, and an exit status is what a runner and a
    human read first, so both must agree (#16960).
    """
    _fake_base_tree(tmp_path, module, source, init_source=init_source)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    record = _record_line(result.stdout)
    _require(
        result.returncode != 0,
        f"an import fault must not exit 0: {result.returncode} {record}",
    )
    _require(
        f"state=unavailable outcome={outcome} verdict=unverified" in record,
        f"the fault must be typed {outcome} unavailable/unverified: {record}",
    )


#: The two run failures the reporter can observe: the module ends the child with
#: its own non-zero status, or the child dies silently and the reporter has to
#: type the absence itself.
RUN_FAILURES = [
    pytest.param("import sys\n\nsys.exit(7)\n", "module_nonzero_exit", 7, id="exit-7"),
    pytest.param("import os\n\nos._exit(0)\n", "no_verdict_data", 3, id="dead-probe"),
]


@pytest.mark.parametrize(
    "module,step_name", sorted(MODULE_STEP_NAMES.items()), ids=sorted(MODULE_STEP_NAMES)
)
@pytest.mark.parametrize("source,outcome,exit_code", RUN_FAILURES)
def test_a_run_failure_is_its_own_nonzero_record(
    tmp_path: Path,
    module: str,
    step_name: str,
    source: str,
    outcome: str,
    exit_code: int,
) -> None:
    """A run that never produced a verdict is a failure, not a green silence."""
    _fake_base_tree(tmp_path, module, source)
    body = _step_body(_load_workflow(), "lint", step_name)
    result = _run_step_body(body, tmp_path, {})
    record = _record_line(result.stdout)
    _require(
        result.returncode == exit_code,
        f"a run failure must exit {exit_code}: {result.returncode} {record}",
    )
    _require(
        f"state=unavailable outcome={outcome} verdict=unverified" in record,
        f"the run failure must be typed {outcome} unavailable/unverified: {record}",
    )
    _require(
        "state=available" not in result.stdout
        or "outcome=ran verdict=pass" not in result.stdout,
        f"a run failure is never a verdict: {result.stdout}",
    )


def test_the_three_terminal_outcomes_are_three_distinct_records(
    tmp_path: Path,
) -> None:
    """A recognized fault, a real verdict and a run failure must not collide."""
    module = "shared_scripts.pr_closing_ref"
    step_name = MODULE_STEP_NAMES[module]
    body = _step_body(_load_workflow(), "lint", step_name)

    scenarios = {
        "verdict": ("print('PASS: VERDICT DATA')\n", ""),
        "fault": ('raise RuntimeError("boom")\n', ""),
        "run-failure": ("import os\n\nos._exit(0)\n", ""),
    }
    records: dict[str, str] = {}
    for label, (source, init_source) in scenarios.items():
        workdir = tmp_path / label
        workdir.mkdir()
        _fake_base_tree(workdir, module, source, init_source=init_source)
        records[label] = _record_line(_run_step_body(body, workdir, {}).stdout)

    _require(
        len(set(records.values())) == len(records),
        f"two terminal outcomes share one record: {records}",
    )
    _require(
        "state=available outcome=ran verdict=pass" in records["verdict"],
        f"the verdict record must be available/ran/pass: {records['verdict']}",
    )
    _require(
        "state=unavailable outcome=runtime_defect verdict=unverified"
        in records["fault"],
        f"the fault record must be typed unavailable: {records['fault']}",
    )
    _require(
        "state=unavailable outcome=no_verdict_data verdict=unverified"
        in records["run-failure"],
        f"the run-failure record must be typed unavailable: {records['run-failure']}",
    )


def test_a_real_verdict_is_the_only_zero_exit(tmp_path: Path) -> None:
    """Positive control: the happy path stays green, so the rule is not 'fail'."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: VERDICT DATA")\n')
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 0,
        f"a real verdict must exit 0: {result.returncode} {result.stdout}",
    )
    _require(
        "state=available outcome=ran verdict=pass" in _record_line(result.stdout),
        f"the happy path must read available/ran/pass: {result.stdout}",
    )


def test_availability_and_policy_are_two_labels_not_one(tmp_path: Path) -> None:
    """An unavailable validator is not the same fact as a report-only policy."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, None)
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    lines = result.stdout.splitlines()
    state = [line for line in lines if "state=unavailable" in line]
    policy = [line for line in lines if "policy=report_only" in line]
    _require(len(state) == 1, f"exactly one availability line expected: {lines}")
    _require(len(policy) == 1, f"exactly one policy line expected: {lines}")
    _require(
        state[0] != policy[0] and "policy=" not in state[0],
        "the unavailable state and the policy warning must not share one label",
    )
    _require(
        "outcome=absent_from_base" in state[0] and "verdict=unverified" in state[0],
        f"the availability line must carry its own code and verdict: {state[0]}",
    )


#: The verdict vocabulary is a contract: a recognised terminal line is the only
#: shape that can promote a run, and PASS/REPORT are the only zero-exit labels.
@pytest.mark.parametrize(
    "output,verdict",
    [("PASS: fine\n", "pass"), ("REPORT: advisory\n", "report")],
)
def test_a_recognised_verdict_is_typed(
    tmp_path: Path, output: str, verdict: str
) -> None:
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, f"print({output!r})\n")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 0,
        f"a recognised verdict exits 0: {result.returncode} {result.stdout}",
    )
    _require(
        f"state=available outcome=ran verdict={verdict}" in _record_line(result.stdout),
        f"{output!r} must be typed {verdict}: {result.stdout}",
    )


@pytest.mark.parametrize(
    "source",
    [
        pytest.param('print("MAYBE: not a verdict")\n', id="unknown-label"),
        pytest.param('print("PASS: one")\nprint("REPORT: two")\n', id="two-terminals"),
        pytest.param('print("FAIL: no exit")\n', id="fail-without-its-exit"),
    ],
)
def test_nonblank_output_without_one_valid_verdict_is_unavailable(
    tmp_path: Path, source: str
) -> None:
    """Nonblank text is not a verdict: the old rule promoted any output."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, source)
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 3,
        f"an unrecognised run must exit 3: {result.returncode} {result.stdout}",
    )
    _require(
        "state=available" not in result.stdout,
        f"nonblank text must never be promoted to a verdict: {result.stdout}",
    )


def test_a_fail_verdict_keeps_its_own_exit(tmp_path: Path) -> None:
    """FAIL is a recognised verdict only together with its non-zero exit."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("FAIL: enforced")\nraise SystemExit(1)\n')
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(result.returncode == 1, f"FAIL's exit must survive: {result.stdout}")
    _require(
        "state=available outcome=ran verdict=fail" in _record_line(result.stdout),
        f"FAIL with exit 1 is a typed verdict: {result.stdout}",
    )


def test_a_failing_module_does_not_read_green(tmp_path: Path) -> None:
    """pipefail stays: the module's own exit status is not swallowed by tee."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, "import sys\n\nsys.exit(7)\n")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 7,
        f"the module's exit status must survive the tee pipe: {result.returncode} "
        f"{result.stdout}{result.stderr}",
    )
    _require(
        "state=available" not in result.stdout,
        f"a module that exits on its own is never a pass: {result.stdout}",
    )


def test_a_keyboard_interrupt_is_control_flow_not_a_swallowed_skip(
    tmp_path: Path,
) -> None:
    """KeyboardInterrupt is control flow: the probe must not turn it into a 0."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, "raise KeyboardInterrupt\n")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode != 0,
        "a keyboard interrupt must not be swallowed into a report-only success: "
        f"{result.returncode} {result.stdout}{result.stderr}",
    )
    _require(
        "state=available" not in result.stdout,
        f"a control-flow exception is never a pass: {result.stdout}",
    )
    # It must not be mislabelled as an ordinary handled probe outcome either.
    _require(
        "outcome=ran" not in result.stdout
        and "outcome=import_defect" not in result.stdout,
        f"a keyboard interrupt is not a handled condition: {result.stdout}",
    )


def test_the_probe_catches_no_control_flow_exception() -> None:
    """`except BaseException` swallowed SystemExit/KeyboardInterrupt (#16960)."""
    text = PROBE_SCRIPT.read_text(encoding="utf-8")
    _require(
        "except BaseException" not in text,
        "the probe must not catch BaseException, which swallows control flow",
    )
    # SystemExit is read (clean exit vs typed payload) and ordinary faults are
    # typed; KeyboardInterrupt is deliberately not caught.
    _require(
        "except SystemExit" in text and "except Exception" in text,
        "the probe must type faults while leaving control flow visible",
    )


def test_pr_payload_and_runner_path_never_reach_the_routine_log(
    tmp_path: Path,
) -> None:
    """No path, payload or pull-request field may appear in the routine log."""
    module = "shared_scripts.pr_closing_ref"
    # A verbose linter that echoes the PR body it was handed, as a verdict.
    _fake_base_tree(
        tmp_path,
        module,
        'import os\nprint("PASS: saw " + os.environ["PR_BODY_JSON"])\n',
    )
    event = tmp_path / "canary-event.json"
    event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "title": "CANARY_TITLE",
                    "body": "CANARY_BODY_MARKER",
                    "labels": [{"name": "CANARY_LABEL"}],
                    "user": {"login": "CANARY_AUTHOR"},
                }
            }
        ),
        encoding="utf-8",
    )
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {"GITHUB_EVENT_PATH": str(event)})
    reported = result.stdout + _summary(tmp_path)
    for token in (
        "CANARY_BODY_MARKER",
        "CANARY_TITLE",
        "CANARY_AUTHOR",
        "CANARY_LABEL",
    ):
        _require(
            token not in reported,
            f"{token} must not reach the log or summary: {reported}",
        )
    # The event-bound path still delivered the body to the module (so the probe
    # is not simply losing the input); it is kept only in the runner-local file.
    _require(
        "CANARY_BODY_MARKER" in _detail(tmp_path, module),
        "the module must still receive the body via the event-bound path",
    )
    _require(
        str(tmp_path) not in reported and "/pr-body-lint/" not in reported,
        f"the runner-local path must not reach the log: {reported}",
    )
    _require(
        "detail_ref=" in result.stdout,
        f"a stable identifier must replace the path: {result.stdout}",
    )
    _require(
        "state=available" in result.stdout,
        f"a module that saw the body and produced output is available: {result.stdout}",
    )


def test_the_probe_never_discards_the_import_error() -> None:
    """`2>/dev/null` on the import probe is what hid all three states."""
    text = PROBE_SCRIPT.read_text(encoding="utf-8")
    _require(
        'python3 -c "import' not in text,
        "the swallow-everything import probe is back",
    )
    _require(
        "2>/dev/null" not in text,
        "an error path in the probe is silenced again",
    )


# --- Awkward inputs and the local-diagnostics boundary ---------------------


def test_a_string_system_exit_payload_is_captured_and_redacted(
    tmp_path: Path,
) -> None:
    """A non-integer SystemExit is payload: typed, local, never raw in the log."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'raise SystemExit("boom at " + __file__)\n')
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 4,
        f"a non-integer SystemExit payload must exit 4: {result.returncode} "
        f"{result.stdout}{result.stderr}",
    )
    _assert_only_outcome(result.stdout, "module_system_exit")
    _require(
        "boom at" not in result.stdout + _summary(tmp_path),
        f"the payload must stay out of the log and summary: {result.stdout}",
    )
    detail = _detail(tmp_path, module)
    _require("boom at" in detail, f"the payload must be kept locally: {detail}")
    _require(
        str(tmp_path) not in detail and "/pr-body-lint/" not in detail,
        f"the local detail must not carry an absolute runner path: {detail}",
    )


def test_a_diagnostic_emitted_before_the_module_runs_is_captured(
    tmp_path: Path,
) -> None:
    """Package-import diagnostics happen before the module body; capture them."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(
        tmp_path,
        module,
        'print("PASS: ok")\n',
        init_source=('import sys\nprint("EARLY DIAG " + __file__, file=sys.stderr)\n'),
    )
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 0,
        f"an early diagnostic is not a fault: {result.returncode} {result.stdout}",
    )
    _require(
        "EARLY DIAG" not in result.stdout + _summary(tmp_path),
        f"the early diagnostic must not reach the log: {result.stdout}",
    )
    detail = _detail(tmp_path, module)
    _require(
        "EARLY DIAG" in detail,
        f"the early diagnostic must be captured locally: {detail}",
    )
    _require(
        str(tmp_path) not in detail and "/pr-body-lint/" not in detail,
        f"the captured diagnostic must be redacted: {detail}",
    )


@pytest.mark.parametrize(
    "payload,outcome",
    [
        pytest.param(None, "event_missing", id="no-such-file"),
        pytest.param("{not json", "event_invalid", id="malformed-json"),
        pytest.param("{}", "event_invalid", id="empty-object"),
        pytest.param('{"pull_request": []}', "event_invalid", id="wrong-shape"),
    ],
)
def test_a_failed_event_read_is_an_error_not_an_empty_payload(
    tmp_path: Path, payload: str | None, outcome: str
) -> None:
    """An empty event must not silently satisfy a check a real payload fails."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(
        tmp_path,
        module,
        'import os\n\nassert os.environ["PR_BODY_JSON"]\nprint("PASS: ok")\n',
    )
    event = tmp_path / "payload.json"
    if payload is None:
        event = tmp_path / "missing.json"
    else:
        event.write_text(payload, encoding="utf-8")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {"GITHUB_EVENT_PATH": str(event)})
    _require(
        result.returncode == 3,
        f"an unusable event is a probe fault: {result.returncode} {result.stdout}",
    )
    _assert_only_outcome(result.stdout, outcome)


def test_the_local_detail_file_is_bounded(tmp_path: Path) -> None:
    """A chatty module cannot grow the runner workspace without a limit."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: " + "x" * (200 * 1024))\n')
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(result.returncode == 0, f"the verdict still stands: {result.stdout}")
    detail = _detail(tmp_path, module)
    _require(
        "detail truncated at" in detail,
        "the detail file must say it was truncated",
    )
    _require(
        len(detail.encode("utf-8")) < 70_000,
        f"the detail file must stay near its 64 KiB bound: {len(detail)} chars",
    )


def _step(workflow: dict[Any, Any], job_id: str, step_name: str) -> dict[Any, Any]:
    for step in _steps(workflow["jobs"][job_id]):
        if step.get("name") == step_name:
            return step
    pytest.fail(f"job {job_id!r} has no step named {step_name!r}")


def test_local_diagnostics_are_removed_at_the_end_of_the_job(
    tmp_path: Path,
) -> None:
    """The retention boundary is explicit: job-scoped, then removed."""
    workflow = _load_workflow()
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n')
    probe = _step_body(workflow, "lint", MODULE_STEP_NAMES[module])
    _run_step_body(probe, tmp_path, {})
    detail_dir = tmp_path / "runner_temp" / "pr-body-lint"
    _require(detail_dir.is_dir(), "the probe must have written local diagnostics")
    cleanup = _step(workflow, "lint", "Remove local diagnostics")
    _require(
        str(cleanup.get("if")) == "always()",
        "cleanup must run even when the probe failed",
    )
    result = _run_step_body(
        _step_body(workflow, "lint", "Remove local diagnostics"), tmp_path, {}
    )
    _require(result.returncode == 0, f"cleanup must succeed: {result.stderr}")
    _require(
        not detail_dir.exists(),
        "the local diagnostics must not outlive the job",
    )
    _require(
        str(tmp_path) not in result.stdout + result.stderr,
        f"cleanup must not echo the runner path: {result.stdout}{result.stderr}",
    )


def test_the_two_module_steps_share_one_probe_body() -> None:
    """One probe, two modules: the bodies may differ only by module name."""
    workflow = _load_workflow()
    normalised = [
        _step_body(workflow, "lint", step_name).replace(module, "MODULE")
        for module, step_name in MODULE_STEP_NAMES.items()
    ]
    _require(
        normalised[0] == normalised[1],
        "the two vendored-module steps drifted apart; one probe body must serve both",
    )


# --- Refusing an implicit runner selection ----------------------------------
#
# `runs-on` resolves before any step runs, so the selector itself cannot print a
# refusal; it can only refuse to route hosted implicitly, which ROUTING_CASES
# pin. A warning that says "refusing" while the job proceeds is not a refusal
# (#16960 review): the first step now fails the job on an unset or unknown
# selection, before the checkout and the lint, and says plainly that the runner
# assignment already happened and cannot be gated from a step. The accepted
# values and the assigned label are named, and neither branch moves to a
# different runner (#16993 decision shape).

REFUSAL_STEP = "Refuse an implicit runner selection"
RUNNER_ACCEPTED_VALUES = ("hosted", "local")
REFUSED_MODES: list[str | None] = [None, "", "auto", "public"]


def _refusal_body(job_id: str) -> str:
    return _step_body(_load_workflow(), job_id, REFUSAL_STEP)


@pytest.mark.parametrize("job_id", RUNNER_JOBS)
@pytest.mark.parametrize("mode", REFUSED_MODES)
def test_an_unset_or_unknown_runner_selection_is_refused(
    tmp_path: Path,
    job_id: str,
    mode: str | None,
) -> None:
    env = {} if mode is None else {"CI_RUNNER_MODE": mode}
    result = _run_step_body(_refusal_body(job_id), tmp_path, env)
    reported = result.stdout + result.stderr
    _require(
        result.returncode != 0,
        f"a refusal must fail the job before the checkout, not warn and continue: "
        f"{reported}",
    )
    _require(
        "::error::" in reported,
        f"the refusal must be an error annotation, not a quiet echo: {reported}",
    )
    _require("refus" in reported.lower(), f"the step must say it refuses: {reported}")
    for value in RUNNER_ACCEPTED_VALUES:
        _require(
            value in reported,
            f"the refusal must name the accepted value {value!r}: {reported}",
        )
    if mode is None or mode == "":
        _require(
            "unset" in reported.lower(),
            f"an unset selection must be reported as unset: {reported}",
        )
    else:
        _require(
            mode in reported,
            f"the refusal must name the rejected value {mode!r}: {reported}",
        )
    _require(
        FLEET in reported,
        f"the refusal must state the label the job really runs on: {reported}",
    )
    _require(
        HOSTED not in reported,
        f"a refusal must never announce the hosted label as selected: {reported}",
    )
    _require(
        "refus" in _summary(tmp_path).lower(),
        "the refusal must reach the job summary, not only the step log",
    )


@pytest.mark.parametrize("mode", list(RUNNER_ACCEPTED_VALUES))
def test_an_explicit_runner_selection_is_not_refused(tmp_path: Path, mode: str) -> None:
    result = _run_step_body(_refusal_body("lint"), tmp_path, {"CI_RUNNER_MODE": mode})
    _require(
        result.returncode == 0,
        f"CI_RUNNER_MODE={mode!r} is a valid selection: {result.stdout}{result.stderr}",
    )
    _require(
        "::warning::" not in result.stdout,
        f"an explicit selection must not warn: {result.stdout}",
    )


def test_both_jobs_share_one_refusal_step() -> None:
    bodies = {_refusal_body(job_id) for job_id in RUNNER_JOBS}
    _require(
        len(bodies) == 1,
        "the two jobs must refuse an implicit selection identically",
    )


def test_the_refusal_is_the_first_thing_the_job_does() -> None:
    """No side effect may precede the refusal."""
    for job_id in RUNNER_JOBS:
        steps = _steps(_load_workflow()["jobs"][job_id])
        _require(
            steps[0].get("name") == REFUSAL_STEP,
            f"{job_id}: the refusal must be the first step, got "
            f"{[step.get('name') for step in steps]}",
        )


def test_a_refused_selection_never_resolves_to_the_hosted_runner() -> None:
    """The refusal and the expression must agree: refused modes are fleet modes."""
    workflow = _load_workflow()
    for job_id in RUNNER_JOBS:
        expression = _runs_on(workflow, job_id)
        for mode in REFUSED_MODES:
            for private in (False, True):
                _require(
                    _selected_runner(expression, private=private, mode=mode) == FLEET,
                    f"{job_id}: refused selection {mode!r} (private={private}) "
                    f"must not reach {HOSTED}",
                )


def test_a_runner_without_python3_reports_the_interpreter_not_the_base_file(
    tmp_path: Path,
) -> None:
    """A step that cannot start python3 is its own state, and stays report-only."""
    if BASH is None:
        pytest.skip("bash is unavailable on this host")
    needed = ("tee", "mkdir", "rm", "cat")
    resolved = {name: shutil.which(name) for name in needed}
    paths = {name: path for name, path in resolved.items() if path is not None}
    if len(paths) != len(needed):
        pytest.skip(
            f"cannot build a PATH without python3: missing "
            f"{sorted(set(needed) - set(paths))}"
        )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    try:
        for name, path in paths.items():
            (bin_dir / name).symlink_to(path)
    except (OSError, NotImplementedError):
        pytest.skip("this host cannot build the PATH fixture")
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("MODULE RAN")\n')
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {"PATH": str(bin_dir)})
    reported = result.stdout
    _require(
        result.returncode == 0,
        f"a runner without python3 must stay report-only: {reported}{result.stderr}",
    )
    _require(
        NO_INTERPRETER in reported,
        f"the step must say no interpreter is available: {reported}",
    )
    _assert_only_outcome(reported, "no_interpreter")


# --- The same defect class one layer down (the #16960 residuals) ------------
#
# Measured on the previous head, four holes survived the first repair:
#
# * a payload whose ``pull_request`` object carried none of the fields the
#   validators read was defaulted into a real run and printed
#   ``state=available outcome=ran verdict=pass``;
# * text that existed only on stderr was typed "finished without producing any
#   verdict output", a claim the reporter cannot make about a noisy run;
# * a fault inside the reporter (an unwritable diagnostics root, a summary sink
#   that is not a file, an undecodable payload) printed a runner-absolute
#   traceback and no terminal record at all;
# * the two validator steps were sequenced by the runner's implicit
#   ``success()``, so a fault in the first one skipped the second step and its
#   record never existed;
# * the child's pipes were buffered whole, so "bounded" described the detail
#   file only, never what the reporter actually held.
#
# Each is pinned below at the layer where it lives.


def _status_layer() -> Any:
    """Load the shared status layer by path, without its package import chain."""
    spec = importlib.util.spec_from_file_location("_lint_status", PROBE_SCRIPT)
    _require(
        spec is not None and spec.loader is not None,
        "the shared status layer cannot be loaded by path",
    )
    layer = importlib.util.module_from_spec(spec)
    # dataclass fields resolve through sys.modules during exec_module.
    sys.modules[spec.name] = layer
    try:
        _require(spec.loader is not None, "the status layer has no loader")
        spec.loader.exec_module(layer)
    finally:
        sys.modules.pop(spec.name, None)
    return layer


def _gate(step_name: str) -> str:
    """The runner condition one probe step declares, or fail.

    A step without an explicit ``if`` inherits ``success()``, which is exactly
    how one validator silences the other.
    """
    gate = _step(_load_workflow(), "lint", step_name).get("if")
    _require(
        isinstance(gate, str) and gate.strip().startswith("${{"),
        f"probe step {step_name!r} must declare its own runner condition: the "
        "implicit success() lets a fault in the sibling probe skip this step",
    )
    return str(gate)


#: The context a runner would hold when the first probe faulted: the base tree
#: arrived, the sibling step failed.
GATE_AFTER_SIBLING_FAULT = {
    "steps": {
        "base_checkout": {"outcome": "success"},
        "closing_ref_probe": {"outcome": "failure"},
        "closes_link_probe": {"outcome": "failure"},
    }
}
#: The context when there is no trusted base tree to lint.
GATE_AFTER_CHECKOUT_FAILURE = {
    "steps": {
        "base_checkout": {"outcome": "failure"},
        "closing_ref_probe": {"outcome": "skipped"},
        "closes_link_probe": {"outcome": "skipped"},
    }
}


@pytest.mark.parametrize("step_name", sorted(MODULE_STEP_NAMES.values()))
def test_a_probe_is_gated_on_the_base_tree_not_on_its_sibling(step_name: str) -> None:
    """A validator's run may depend on the checkout, never on the other verdict."""
    expression = _gate(step_name)
    step = _step(_load_workflow(), "lint", step_name)
    _require(
        isinstance(step.get("id"), str) and bool(str(step["id"]).strip()),
        f"probe step {step_name!r} needs an id so a consumer can branch on it "
        "without parsing the log",
    )
    _require(
        bool(_Selector(expression, GATE_AFTER_SIBLING_FAULT).evaluate()),
        f"{step_name!r} must still run when the sibling probe faulted: {expression}",
    )
    _require(
        not _Selector(expression, GATE_AFTER_CHECKOUT_FAILURE).evaluate(),
        f"{step_name!r} must not run without a trusted base tree: {expression}",
    )


def test_one_validator_fault_still_emits_the_other_terminal_record(
    tmp_path: Path,
) -> None:
    """Two validators, one fault: two records, each carrying its own code."""
    workflow = _load_workflow()
    faulty, healthy = "shared_scripts.pr_closing_ref", "shared_scripts.pr_closes_check"
    _fake_base_tree(workflow_dir := tmp_path, faulty, 'raise RuntimeError("boom")\n')
    (workflow_dir / "shared_scripts" / "pr_closes_check.py").write_text(
        'print("REPORT: advisory only")\n', encoding="utf-8"
    )
    _require(
        bool(_Selector(_gate(MODULE_STEP_NAMES[healthy]), GATE_AFTER_SIBLING_FAULT)),
        "the healthy probe is still gated out; both records cannot appear",
    )
    first = _run_step_body(
        _step_body(workflow, "lint", MODULE_STEP_NAMES[faulty]), workflow_dir, {}
    )
    second = _run_step_body(
        _step_body(workflow, "lint", MODULE_STEP_NAMES[healthy]), workflow_dir, {}
    )
    _require(
        first.returncode != 0 and second.returncode == 0,
        f"the fault must stay non-zero and the healthy run green: "
        f"{first.returncode} {second.returncode}",
    )
    fault_record = _record_line(first.stdout)
    healthy_record = _record_line(second.stdout)
    _require(
        f"validator={faulty}" in fault_record
        and "state=unavailable outcome=runtime_defect verdict=unverified"
        in fault_record,
        f"the failing module must carry its own code: {fault_record}",
    )
    _require(
        f"validator={healthy}" in healthy_record
        and "state=available outcome=ran verdict=report" in healthy_record,
        f"the other module must still report: {healthy_record}",
    )
    _require(
        fault_record != healthy_record,
        "the two validators must not collapse into one record",
    )


def test_merged_stderr_noise_is_unknown_never_a_silent_run(tmp_path: Path) -> None:
    """Nonblank merged output with no verdict is UNKNOWN, not "nothing printed"."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(
        tmp_path,
        module,
        "import sys\n"
        'sys.stderr.write("Traceback (most recent call last):\\n")\n'
        'sys.stderr.write("PASS: forged on the diagnostic stream\\n")\n'
        'sys.stderr.write("RuntimeError: nothing was checked\\n")\n',
    )
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    record = _record_line(result.stdout)
    _require(
        result.returncode == 3,
        f"meaningless merged noise must not exit green: {result.returncode} "
        f"{result.stdout}",
    )
    _require(
        "state=unavailable outcome=unknown_verdict verdict=unverified" in record,
        f"a noisy run is UNKNOWN, not a silent one and not a pass: {record}",
    )
    _require(
        "state=available" not in result.stdout and "verdict=pass" not in result.stdout,
        f"a forged stderr PASS must not promote anything: {result.stdout}",
    )


def test_a_truly_silent_run_stays_distinct_from_a_noisy_one(tmp_path: Path) -> None:
    """Positive control: silence is still its own code, so the split is real."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, "checked = 1 + 1\n")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _assert_only_outcome(result.stdout, "no_verdict_data")


#: Envelopes that parse as JSON and even carry a ``pull_request`` object, but
#: hold none of the data a validator reads. Each one used to be defaulted into a
#: run that could report a pass.
UNUSABLE_ENVELOPES = [
    pytest.param('{"pull_request": {}}', id="empty-envelope"),
    pytest.param('{"pull_request": {"title": "feat: x"}}', id="title-only"),
    pytest.param(
        '{"pull_request": {"title": 7, "body": "Closes #1", '
        '"labels": [], "user": {"login": "a"}}}',
        id="numeric-title",
    ),
    pytest.param(
        '{"pull_request": {"title": "t", "body": 7, "labels": [], '
        '"user": {"login": "a"}}}',
        id="numeric-body",
    ),
    pytest.param(
        '{"pull_request": {"title": "t", "body": "", "labels": "closes-waiver", '
        '"user": {"login": "a"}}}',
        id="labels-not-a-list",
    ),
    pytest.param(
        '{"pull_request": {"title": "t", "body": "", "labels": [{"name": 7}], '
        '"user": {"login": "a"}}}',
        id="label-without-a-name",
    ),
    pytest.param(
        '{"pull_request": {"title": "t", "body": "", "labels": [], "user": "a"}}',
        id="author-without-a-login",
    ),
]


@pytest.mark.parametrize("payload", UNUSABLE_ENVELOPES)
def test_an_unusable_envelope_is_a_typed_error_never_a_defaulted_run(
    tmp_path: Path, payload: str
) -> None:
    """No empty-envelope fallback: an unreadable event is an error with a code."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: the payload was assumed")\n')
    event = tmp_path / "payload.json"
    event.write_text(payload, encoding="utf-8")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {"GITHUB_EVENT_PATH": str(event)})
    _require(
        result.returncode == 3,
        f"a defaulted envelope must not exit green: {result.returncode} "
        f"{result.stdout}{result.stderr}",
    )
    _assert_only_outcome(result.stdout, "event_invalid")
    _require(
        "state=available" not in result.stdout,
        f"an empty payload cannot satisfy a check: {result.stdout}",
    )


def test_a_body_the_event_reports_as_null_is_still_a_read_payload(
    tmp_path: Path,
) -> None:
    """A description-less PR is data, not an unreadable event: the run happens."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("REPORT: advisory only")\n')
    event = tmp_path / "payload.json"
    event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "title": "feat: x",
                    "body": None,
                    "labels": [],
                    "user": {"login": "a"},
                }
            }
        ),
        encoding="utf-8",
    )
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {"GITHUB_EVENT_PATH": str(event)})
    _require(
        result.returncode == 0,
        f"a null body is a real payload: {result.returncode} {result.stdout}",
    )
    _require(
        "state=available outcome=ran verdict=report" in _record_line(result.stdout),
        f"the run must be typed from the module, not the envelope: {result.stdout}",
    )


def test_an_unreadable_event_is_typed_and_its_path_stays_local(
    tmp_path: Path,
) -> None:
    """``event_unreadable`` carries a code, and the payload path never leaks."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n')
    event = tmp_path / "locked-event.json"
    event.write_text("{}", encoding="utf-8")
    event.chmod(0)
    readable = True
    try:
        event.read_text(encoding="utf-8")
    except OSError:
        readable = False
    if readable:
        event.chmod(0o600)
        pytest.skip("this user can read a mode-000 file")
    try:
        result = _run_step_body(
            _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module]),
            tmp_path,
            {"GITHUB_EVENT_PATH": str(event)},
        )
    finally:
        event.chmod(0o600)
    _require(
        result.returncode == 3,
        f"an unreadable event is a probe fault: {result.returncode} {result.stdout}",
    )
    _assert_only_outcome(result.stdout, "event_unreadable")
    reported = result.stdout + _summary(tmp_path)
    _require(
        str(tmp_path) not in reported,
        f"the payload path must not reach the log: {reported}",
    )
    detail = _detail(tmp_path, module)
    _require(
        str(tmp_path) not in detail,
        f"the read failure must be redacted before it is kept: {detail}",
    )
    _require(
        "verdict=pass" not in reported and "state=available" not in reported,
        f"an unreadable event is never a verdict: {reported}",
    )


def test_an_undecodable_event_is_typed_and_never_a_traceback(tmp_path: Path) -> None:
    """A payload that cannot be decoded is ``event_unreadable``, with one record."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n')
    event = tmp_path / "payload.bin"
    event.write_bytes(b"\xff\xfe\x00\x01 not a json document at all")
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {"GITHUB_EVENT_PATH": str(event)})
    _require(
        result.returncode == 3,
        f"an undecodable payload is a probe fault: {result.returncode} "
        f"{result.stdout}{result.stderr[:400]}",
    )
    _assert_only_outcome(result.stdout, "event_unreadable")
    _require(
        "Traceback" not in result.stderr and 'File "' not in result.stderr,
        f"the reporter must not leak a traceback: {result.stderr[:400]}",
    )


def test_an_unwritable_diagnostics_root_still_emits_one_record(
    tmp_path: Path,
) -> None:
    """No absolute path and no lost record when the local sink cannot be written."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n')
    locked = tmp_path / "locked-temp"
    locked.mkdir()
    locked.chmod(0o500)
    if _can_write(locked):
        pytest.skip("this host does not enforce directory write permissions")
    try:
        result = _run_step_body(
            _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module]),
            tmp_path,
            {"RUNNER_TEMP": str(locked)},
        )
    finally:
        locked.chmod(0o700)
    reported = result.stdout + result.stderr
    _require(
        "Traceback" not in reported and 'File "' not in reported,
        f"a reporter fault must never print a traceback: {reported[:600]}",
    )
    _require(
        str(tmp_path) not in reported,
        f"no runner-absolute path may reach the log: {reported[:600]}",
    )
    record = _record_line(result.stdout)
    _require(
        "state=unavailable outcome=probe_defect verdict=unverified" in record,
        f"a fault in the reporter is its own typed state: {record}",
    )
    _require(
        "verdict=pass" not in result.stdout,
        f"a module that never ran has no verdict: {result.stdout}",
    )
    _require(
        result.returncode == 3,
        f"a reporter fault is a probe fault: {result.returncode} {record}",
    )


def test_a_directory_on_the_detail_path_does_not_abort_the_run(
    tmp_path: Path,
) -> None:
    """The optional sink may fail; the record it cannot write must not."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n')
    detail_dir = tmp_path / "runner_temp" / "pr-body-lint"
    detail_dir.mkdir(parents=True)
    (detail_dir / f"{module}.detail.log").mkdir()
    result = _run_step_body(
        _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module]), tmp_path, {}
    )
    reported = result.stdout + result.stderr
    _require(
        "Traceback" not in reported and 'File "' not in reported,
        f"a sink fault must not print a traceback: {reported[:600]}",
    )
    record = _record_line(result.stdout)
    _require(
        "state=available outcome=ran verdict=pass" in record,
        f"the verdict stands even when the detail cannot be kept: {record}",
    )
    _require(
        "could not be kept locally" in result.stdout,
        f"the lost detail must be said, not hidden: {result.stdout}",
    )
    _require(
        result.returncode == 0,
        f"a recognised verdict exits 0 with an unwritable detail: "
        f"{result.returncode} {record}",
    )


def test_a_summary_sink_that_is_not_a_file_does_not_displace_the_record(
    tmp_path: Path,
) -> None:
    """A broken optional sink is a note; the terminal record and exit still land."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(tmp_path, module, 'print("PASS: ok")\n')
    sink = tmp_path / "summary-is-a-directory"
    sink.mkdir()
    result = _run_step_body(
        _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module]),
        tmp_path,
        {"GITHUB_STEP_SUMMARY": str(sink)},
    )
    _require(
        "Traceback" not in result.stderr and 'File "' not in result.stderr,
        f"a sink fault must not reach the log: {result.stderr[:600]}",
    )
    _require(
        result.returncode == 0,
        f"a recognised verdict still exits 0 with a broken sink: "
        f"{result.returncode} {result.stdout}",
    )
    _require(
        "state=available outcome=ran verdict=pass" in _record_line(result.stdout),
        f"the record must survive the sink: {result.stdout}",
    )


def _can_write(directory: Path) -> bool:
    marker = directory / "write-probe"
    try:
        marker.write_text("", encoding="utf-8")
    except OSError:
        return False
    finally:
        directory.chmod(0o700)
        marker.unlink(missing_ok=True)
        directory.chmod(0o500)
    return True


def test_the_capture_bound_cannot_fabricate_a_terminal_line() -> None:
    """A truncated stream may lose a verdict, never invent one at the boundary."""
    layer = _status_layer()
    sink = layer._BoundedStream(limit=8)
    sink.feed(b"aaaa")
    sink.feed(b"bbbbbbbbPASS")
    sink.feed(b": forged\n")
    text, dropped = sink.excerpt()
    _require(dropped > 0, f"the sink must report what it dropped: {dropped}")
    _require(
        len(text.encode("utf-8")) <= 8 + 96,
        f"the excerpt must stay near its bound: {len(text)} chars",
    )
    _require(
        "PASS: forged" not in text,
        f"a boundary join must not read as a verdict: {text!r}",
    )
    _require(
        "capture dropped" in text,
        f"the bound must be named in the kept text: {text!r}",
    )


def test_an_untruncated_capture_stays_clean() -> None:
    """Positive control: the bound adds no marker when nothing was dropped."""
    layer = _status_layer()
    sink = layer._BoundedStream(limit=64)
    sink.feed(b"PASS: short\n")
    text, dropped = sink.excerpt()
    _require(
        dropped == 0 and text == "PASS: short\n" and "capture dropped" not in text,
        f"a small stream must pass through unchanged: {text!r} {dropped}",
    )


def test_a_chatty_child_is_bounded_where_it_is_read(tmp_path: Path) -> None:
    """The bound is at the read, so a verbose module cannot grow the reporter."""
    module = "shared_scripts.pr_closing_ref"
    _fake_base_tree(
        tmp_path,
        module,
        "import sys\n"
        "for _ in range(40000):\n"
        '    sys.stdout.write("o" * 100 + "\\n")\n'
        'print("PASS: verdict after the noise")\n',
    )
    body = _step_body(_load_workflow(), "lint", MODULE_STEP_NAMES[module])
    result = _run_step_body(body, tmp_path, {})
    _require(
        result.returncode == 0,
        f"a chatty module still reports its verdict: {result.returncode} "
        f"{result.stdout[:300]}",
    )
    _require(
        "state=available outcome=ran verdict=pass" in _record_line(result.stdout),
        f"the tail of the stream must survive the bound: {result.stdout[:300]}",
    )
    detail = _detail(tmp_path, module)
    _require(
        "capture bound" in detail,
        f"the capture bound must be recorded, not silent: {detail[:200]}",
    )
    _require(
        str(tmp_path) not in detail,
        "the bounded excerpt is still redacted before it is kept",
    )
