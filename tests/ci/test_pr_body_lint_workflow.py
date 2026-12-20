"""Contracts for the report-only PR body lint reusable caller (RM #2427, #16925)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pr-body-lint.yml"
# Recorded output of the pinned Repository_Management closes-link parser.
CONTRACT_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "ci" / "pr_closes_check_contract.json"
)
# A public action pin, not a credential. Do not add `pragma: allowlist
# secret`: `detect-secrets scan --only-allowlisted` disables the allowlist
# filter to verify pragma'd lines, so a pragma here turns the public SHA
# into a reported finding and fails the whole-tree merge_group step.
PINNED_SHA = "4124237d25c8e16b8a92f1a6243400769b5337fe"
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


def test_pr_body_lint_is_a_report_only_pull_request_target_caller() -> None:
    workflow = _load_workflow()
    target = _triggers(workflow)["pull_request_target"]
    _require(set(target["types"]) == {"opened", "edited"}, "unexpected types")
    _require(
        workflow["permissions"]
        == {"contents": "read", "issues": "read", "pull-requests": "read"},
        "permissions must stay read-only",
    )
    job = workflow["jobs"]["lint"]
    _require("runs-on" not in job, "caller must not define runs-on")
    _require(PINNED_SHA in str(job["uses"]), "reusable pin drifted")
    _require(
        set(job["with"]) == {"pr_number", "repo_owner", "repo_name", "enforce_closes"},
        f"unexpected inputs: {sorted(job['with'])}",
    )
    # Closes-link check (#16925) stays report-only until the baseline is
    # measured; flipping to required is a separate owner-gated step.
    enforce = job["with"]["enforce_closes"]
    _require(type(enforce) is bool and enforce is False, "enforce_closes must be false")
    _require(
        "steps" not in job,
        "a reusable-call job cannot run steps, so it cannot check out PR code",
    )
    _require(
        "actions/checkout" not in WORKFLOW.read_text(encoding="utf-8").lower(),
        "caller must not check out PR code",
    )


def test_pr_body_lint_never_runs_on_merge_group() -> None:
    on = _triggers(_load_workflow())
    # merge_group payloads carry no PR body; the check must be a no-op
    # there (handled inside the reusable), never a trigger here.
    _require("merge_group" not in on, "caller must not trigger on merge_group")
    _require(set(on) == {"pull_request_target"}, f"unexpected triggers: {set(on)}")


def test_contract_fixture_was_recorded_at_the_caller_pin() -> None:
    provenance = _load_contract()["provenance"]
    _require(
        provenance["reusable_pin"] == PINNED_SHA,
        "re-record pr_closes_check_contract.json when the reusable pin moves",
    )
    _require(
        provenance["parser_source_ref"] == PINNED_SHA,
        "fixture must be recorded from the parser at the pinned ref",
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


def test_enforcement_stays_off_while_pinned_validator_lacks_the_parser() -> None:
    # The reusable errors when enforce_closes is true and the validator ref
    # has no pr_closes_check.py, so enforcement must wait for the RM bump.
    checkout = _load_contract()["validator_checkout"]
    enforce = _load_workflow()["jobs"]["lint"]["with"]["enforce_closes"]
    if checkout["parser_present_at_ref"] is False:
        _require(enforce is False, "cannot enforce: validator ref lacks the parser")


def test_caller_documents_the_recorded_validator_checkout_state() -> None:
    """The caller comment must match what the pinned reusable can do.

    Review 6431147207 (finding 1) read the old comment as "the reusable
    exempts chore:/docs:/ci:/meta: today". At this pin the reusable still
    checks out a validator ref that predates the parser, so the step emits
    only a report-only skip; the comment has to say so until RM bumps it.
    """
    checkout = _load_contract()["validator_checkout"]
    text = WORKFLOW.read_text(encoding="utf-8")
    _require(
        checkout["ref_in_reusable_at_pin"][:8] in text,
        "caller must name the stale validator ref it is describing",
    )
    if checkout["parser_present_at_ref"]:
        _require(
            "skips" not in text.lower(),
            "drop the validator skip note once the pin carries the parser",
        )
    else:
        _require(
            "skips" in text.lower(),
            "caller must state that the closes-link step skips at this pin",
        )


def test_contract_fixture_replays_against_pinned_parser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay the fixture when a Repository_Management checkout is available.

    Set ``UD_RM_SOURCE`` to a checkout at the pinned ref to re-verify.
    """
    source = os.environ.get("UD_RM_SOURCE", "")
    if not source:
        pytest.skip("UD_RM_SOURCE not set; recorded fixture is the contract")
    monkeypatch.syspath_prepend(source)
    parser = pytest.importorskip("shared_scripts.pr_closes_check")
    contract = _load_contract()
    _require(
        list(parser.EXEMPT_PREFIXES) == contract["exempt_prefixes"],
        "exempt prefixes drifted from the recorded fixture",
    )
    for case in contract["cases"]:
        verdict = parser.evaluate_closes_link(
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
        _require(actual == case["expected"], f"{case['id']}: {actual}")
