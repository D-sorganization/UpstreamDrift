"""Contract tests for the exact-head review binding record (UD #17124).

Offline: GitHub payloads are fixtures shaped like the REST responses for
UD#16993, whose history mixes self-reviews, objections at superseded heads and
approvals stamped earlier than the tip commit.
"""

from __future__ import annotations

from typing import Any

import pytest

from scripts.ci import review_binding

pytestmark = pytest.mark.unit

REPO = "D-sorganization/UpstreamDrift"
PR = 16993
OLD_HEAD = "2" * 40
HEAD = "1" * 40
AUTHOR = "d-sorgcodexagent[bot]"
REVIEWER = "d-sorgclaudeagent[bot]"
OBJECTOR = "d-sorggeneralagent[bot]"
BLOCKER_ID = 101
BINDING_ID = 202


def _review(
    review_id: int, login: str, state: str, sha: str, submitted: str
) -> dict[str, Any]:
    return {
        "id": review_id,
        "user": {"login": login},
        "state": state,
        "commit_id": sha,
        "submitted_at": submitted,
    }


def _commit(sha: str, login: str | None, committed: str) -> dict[str, Any]:
    user = None if login is None else {"login": login}
    return {
        "sha": sha,
        "author": user,
        "committer": user,
        "commit": {"committer": {"date": committed}},
    }


@pytest.fixture
def snapshot() -> dict[str, Any]:
    return {
        "pull": {
            "number": PR,
            "commits": 2,
            "user": {"login": AUTHOR},
            "head": {"sha": HEAD},
            "base": {"repo": {"full_name": REPO}},
        },
        "commits": [
            _commit(OLD_HEAD, AUTHOR, "2026-12-21T07:04:17Z"),
            _commit(HEAD, AUTHOR, "2026-12-21T23:21:10Z"),
        ],
        "reviews": [
            _review(
                BLOCKER_ID,
                OBJECTOR,
                "CHANGES_REQUESTED",
                OLD_HEAD,
                "2026-12-21T07:25:25Z",
            ),
            _review(BINDING_ID, REVIEWER, "APPROVED", HEAD, "2026-12-22T13:24:55Z"),
        ],
    }


@pytest.fixture
def dispositions() -> list[dict[str, Any]]:
    return [
        {
            "review_id": BLOCKER_ID,
            "disposition": "resolved",
            "rationale": "Fleet pin restored; ci-standard.yml is not in the diff.",
            "disposed_by": REVIEWER,
        }
    ]


def _build(
    snapshot: dict[str, Any],
    dispositions: list[dict[str, Any]],
    review_id: int = BINDING_ID,
) -> dict[str, Any]:
    return review_binding.build_record(
        snapshot, dispositions, repo=REPO, pr=PR, review_id=review_id
    )


def _codes(record: dict[str, Any]) -> set[str]:
    return {reason["code"] for reason in record["reasons"]}


def test_independent_exact_head_review_binds(snapshot, dispositions) -> None:
    record = _build(snapshot, dispositions)

    assert record["bound"] is True
    assert record["reasons"] == []
    assert (record["repository"], record["pull_request"]) == (REPO, PR)
    assert record["review"] == {
        "id": BINDING_ID,
        "reviewer": REVIEWER,
        "state": "APPROVED",
        "reviewed_head": HEAD,
        "submitted_at": "2026-12-22T13:24:55Z",
    }
    assert record["head"] == {"sha": HEAD, "committed_at": "2026-12-21T23:21:10Z"}
    assert record["independence"]["independent"] is True
    assert record["independence"]["contributors"] == [AUTHOR]
    assert record["objections"][0]["disposition"]["disposition"] == "resolved"


def test_review_of_a_superseded_head_does_not_bind(snapshot, dispositions) -> None:
    snapshot["reviews"][1]["commit_id"] = OLD_HEAD
    assert _codes(_build(snapshot, dispositions)) == {"stale-head"}


@pytest.mark.parametrize("submitted", ["2026-12-21T17:33:17Z", "2026-12-21T23:21:10Z"])
def test_review_must_be_strictly_after_the_tip_commit(
    snapshot, dispositions, submitted
) -> None:
    snapshot["reviews"][1]["submitted_at"] = submitted
    assert _codes(_build(snapshot, dispositions)) == {"review-not-after-tip"}


@pytest.mark.parametrize("state", ["COMMENTED", "DISMISSED", "CHANGES_REQUESTED"])
def test_only_an_approval_binds(snapshot, dispositions, state) -> None:
    snapshot["reviews"][1]["state"] = state
    assert _codes(_build(snapshot, dispositions)) == {"not-approved"}


@pytest.mark.parametrize("login", [AUTHOR, "D-SorgCodexAgent"])
def test_author_cannot_be_the_reviewer(snapshot, dispositions, login) -> None:
    snapshot["reviews"][1]["user"]["login"] = login
    assert "not-independent" in _codes(_build(snapshot, dispositions))


@pytest.mark.parametrize("role", ["author", "committer"])
def test_commit_contributor_cannot_be_the_reviewer(
    snapshot, dispositions, role
) -> None:
    snapshot["commits"][0][role] = {"login": REVIEWER}
    assert "not-independent" in _codes(_build(snapshot, dispositions))


def test_green_ci_never_substitutes_for_independence(snapshot, dispositions) -> None:
    snapshot["reviews"][1]["user"]["login"] = AUTHOR
    without_ci = _build(snapshot, dispositions)
    snapshot["check_runs"] = [{"name": "quality-gate", "conclusion": "success"}]
    assert _build(snapshot, dispositions) == without_ci
    assert without_ci["bound"] is False


def test_unattributed_commit_leaves_independence_unproven(
    snapshot, dispositions
) -> None:
    snapshot["commits"][0]["author"] = None
    record = _build(snapshot, dispositions)
    assert _codes(record) == {"independence-unproven"}
    assert record["independence"]["independent"] is False


@pytest.mark.parametrize("state", ["CHANGES_REQUESTED", "DISMISSED"])
def test_earlier_objection_needs_an_explicit_disposition(snapshot, state) -> None:
    snapshot["reviews"][0]["state"] = state
    record = _build(snapshot, [])
    assert _codes(record) == {"undisposed-objection"}
    assert record["objections"][0]["review_id"] == BLOCKER_ID
    assert record["objections"][0]["disposition"] is None


def test_objectors_later_approval_is_not_an_implicit_disposition(snapshot) -> None:
    snapshot["reviews"][1]["user"]["login"] = OBJECTOR
    assert _codes(_build(snapshot, [])) == {"undisposed-objection"}


def test_contributor_cannot_dispose_of_an_objection(snapshot, dispositions) -> None:
    dispositions[0]["disposed_by"] = AUTHOR
    assert _codes(_build(snapshot, dispositions)) == {"disposition-not-independent"}


def test_objection_after_the_binding_review_stays_open(snapshot, dispositions) -> None:
    snapshot["reviews"][0]["submitted_at"] = "2026-12-22T14:00:00Z"
    assert _codes(_build(snapshot, dispositions)) == {"later-objection"}


@pytest.mark.parametrize(
    "change",
    [
        {"review_id": 999},
        {"review_id": BINDING_ID},
        {"review_id": True},
        {"disposition": "dismissed"},
        {"rationale": "  "},
        {"disposed_by": ""},
        {"ci": "green"},
    ],
)
def test_malformed_disposition_is_a_contract_violation(
    snapshot, dispositions, change
) -> None:
    dispositions[0].update(change)
    with pytest.raises(review_binding.ReviewBindingError):
        _build(snapshot, dispositions)


def test_duplicate_disposition_is_a_contract_violation(snapshot, dispositions) -> None:
    with pytest.raises(review_binding.ReviewBindingError, match="duplicate"):
        _build(snapshot, dispositions * 2)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("pull", "base", "repo", "full_name"), "D-sorganization/AffineDrift"),
        (("pull", "number"), 6229),
        (("pull", "head", "sha"), HEAD[:8]),
        (("pull", "commits"), 300),  # truncated commit list
        (("commits", 1, "sha"), OLD_HEAD),  # tip is not the head
        (("commits",), "not-a-list"),
        (("reviews",), []),  # binding review absent
        (("reviews", 1, "submitted_at"), "2026-12-22T13:24:55"),  # no offset
    ],
)
def test_inconsistent_evidence_fails_closed(
    snapshot, dispositions, path, value
) -> None:
    target: Any = snapshot
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(review_binding.ReviewBindingError):
        _build(snapshot, dispositions)
