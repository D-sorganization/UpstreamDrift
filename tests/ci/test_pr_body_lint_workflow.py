"""Contracts for the report-only PR body lint reusable caller (RM #2427, #16925)."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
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
    # The replay proves source identity against this blob; a blank or short
    # value would silently switch that guard off.
    _require(len(_recorded_parser_blob()) == 40, "parser blob id must be pinned")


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
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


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
