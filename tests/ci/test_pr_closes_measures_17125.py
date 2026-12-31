"""Separate keyword syntax, issue linkage and closure in the closes-link parsers.

Grounded at `origin/main` 6971ce439 (#17125): `evaluate_closes_link` returned a
pass for a prose closing verb followed by a ref and for the colon form
``Closes: #N``, while `validate_closing_reference` refused the same bodies. The
two vendored parsers therefore measured different things and a real pull
request (17022, 17023, 17024) passed one and failed the other.

The fix reports the three measures separately -- ``keyword_present`` (the verb
appears), ``linked_issue``/``closing_refs`` (exactly one anchored reference, the
form GitHub honours) and ``closure_verified`` (owned by
`validate_closing_reference`, which can reach GitHub) -- and names the
disagreement with a reason code instead of collapsing them into one boolean.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shared_scripts.pr_closes_check import evaluate_closes_link
from shared_scripts.pr_closing_ref import validate_closing_reference

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "ci" / "pr_closes_check_contract.json"
)
REPO = "D-sorganization/UpstreamDrift"
#: The PR's own number stays distinct from the referenced issue so a
#: self-reference refusal cannot be mistaken for the verdict under test.
PR_NUMBER = 17022


def _require(condition: bool, message: str) -> None:
    """Fail the test explicitly; bare asserts vanish under ``python -O``."""
    if not condition:
        pytest.fail(message)


def _open_issue(_repo: str, _number: int) -> dict[str, str]:
    """Every target resolves to an open issue: closure is not what is measured."""
    return {"kind": "issue", "state": "OPEN"}


#: (title, body, passed, reason_code) -- one row per disagreement shape.
CASES = (
    pytest.param(
        "fix: repair a probe",
        "Spec: none\n\nThis fixes the flaky gate.\n",
        False,
        "keyword_without_linkage",
        id="prose-keyword-only",
    ),
    pytest.param(
        "feat: add a probe",
        "Closes: #16925\n",
        False,
        "keyword_without_linkage",
        id="colon-form-is-not-a-link",
    ),
    pytest.param(
        "feat: add a probe",
        "Closes #16925\nCloses #16988\n",
        False,
        "multiple_closing_references",
        id="two-closing-lines-are-ambiguous",
    ),
    pytest.param(
        "fix: repair a probe",
        "The pre-fix head was red.\n\nCloses #16925\n",
        True,
        "closing_reference_linked",
        id="one-link-plus-prose-verb",
    ),
    pytest.param(
        "feat: add a probe",
        "Refs #16925\n",
        False,
        "no_keyword_no_linkage",
        id="refs-only",
    ),
)


@pytest.mark.parametrize("title,body,passed,reason_code", CASES)
def test_the_two_parsers_reach_one_verdict_on_the_same_body(
    title: str, body: str, passed: bool, reason_code: str
) -> None:
    """A body may not pass one vendor's parser and fail the other (#17125)."""
    verdict = evaluate_closes_link(title, body, [])
    reported = getattr(verdict, "reason_code", "")
    _require(
        reported == reason_code,
        f"reason code must name the measure that disagreed: expected "
        f"{reason_code!r}, got {reported!r} ({verdict.reason})",
    )
    reference = validate_closing_reference(
        body, repo=REPO, pr_number=PR_NUMBER, labels=[], lookup=_open_issue
    )
    _require(
        reference.valid is passed,
        f"closes-link parser said passed={verdict.passed} while the closing-ref "
        f"validator said valid={reference.valid} for {body!r} "
        f"({verdict.reason} / {reference.message})",
    )


def test_every_reason_code_is_declared_in_one_vocabulary() -> None:
    """A disagreement is only readable if the codes are a closed vocabulary."""
    from shared_scripts.pr_closes_check import REASON_CODES

    for case in CASES:
        title, body, _passed, reason_code = case.values
        verdict = evaluate_closes_link(title, body, [])
        _require(
            verdict.reason_code in REASON_CODES,
            f"{verdict.reason_code!r} is not declared in REASON_CODES",
        )
        _require(
            verdict.reason_code == reason_code,
            f"case {reason_code!r} reported {verdict.reason_code!r}",
        )


def test_keyword_linkage_and_closure_are_three_separate_measurements() -> None:
    """The verb, the reference and the closure are reported independently."""
    prose = evaluate_closes_link(
        "fix: repair a probe", "This fixes the flaky gate.\n", []
    )
    _require(prose.passed is False, "a prose closing verb is not a linkage")
    _require(prose.keyword_present is True, "the closing verb must be measured")
    _require(prose.linked_issue is None, "no anchored reference means no linked issue")
    _require(prose.closing_refs == (), "a prose verb yields no closing reference")
    _require(
        prose.closure_verified is None,
        "this parser never reaches GitHub, so it cannot verify closure",
    )

    linked = evaluate_closes_link("fix: repair a probe", "Closes #16925\n", [])
    _require(linked.passed is True, "one anchored closing reference is a pass")
    _require(linked.keyword_present is True, "the verb is present in the link line")
    _require(linked.linked_issue == "#16925", "the linked issue must be reported")
    _require(linked.closing_refs == ("#16925",), "the reference must be extracted")
    _require(
        linked.closure_verified is None,
        "a pass is a linkage measurement, never a claim that the issue closes",
    )
    _require(
        "linked" in linked.reason.lower(),
        f"a pass must be worded as linkage, not closure: {linked.reason!r}",
    )


def test_a_prose_verb_does_not_disqualify_one_closing_reference() -> None:
    """PRs 17022/17023/17024: one `Closes #N` line plus narrative verbs.

    The validator used to count closing verbs anywhere in the body and demand
    exactly one, so ordinary prose ("pre-fix", "this resolves") refused a body
    with a single valid reference, while the other vendored parser passed it.
    """
    body = "The pre-fix head was red, and this resolves the gate.\n\nCloses #16925\n"
    result = validate_closing_reference(
        body, repo=REPO, pr_number=PR_NUMBER, labels=[], lookup=_open_issue
    )
    _require(
        result.valid is True,
        f"one closing reference must survive narrative prose: {result.message!r}",
    )
    _require(
        result.message == "Closing reference targets open issue #16925.",
        f"the verdict must name the linked issue: {result.message!r}",
    )


def test_two_closing_references_are_still_refused_by_both_parsers() -> None:
    """Ambiguity is refused on the reference count, not on a verb count."""
    body = "Closes #16925\nCloses #16988\n"
    result = validate_closing_reference(
        body, repo=REPO, pr_number=PR_NUMBER, labels=[], lookup=_open_issue
    )
    _require(result.valid is False, "two targets are still exactly-one violations")
    _require(
        "exactly one closing reference" in result.message,
        f"the refusal must stay reason-coded on the count: {result.message!r}",
    )


def test_the_recorded_contract_still_recomputes_against_the_vendored_parser() -> None:
    """The recorded fixture is the acceptance contract for this copy (#16925).

    Not re-recorded: only the verdict classes it records are recomputed.
    """
    contract: dict[str, Any] = json.loads(CONTRACT_FIXTURE.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for case in contract["cases"]:
        verdict = evaluate_closes_link(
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
            mismatches.append(f"{case['id']}: {actual} != {case['expected']}")
    _require(
        not mismatches,
        f"the recorded verdicts no longer recompute: {mismatches}",
    )
