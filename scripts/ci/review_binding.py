"""Bind one authoritative review to the exact head of a pull request (UD #17124).

The record names the repository, pull request, review ID, full reviewed head,
review and tip-commit timestamps, reviewer independence, and the disposition of
every other blocking review. It is ``bound`` only when all of these hold:

* the review is an ``APPROVED`` review of the current head, submitted strictly
  after the tip commit's committer date;
* the reviewer is neither the pull request author nor an author or committer of
  any commit in it, and every commit resolves to a GitHub account;
* every other ``CHANGES_REQUESTED`` or ``DISMISSED`` review was submitted before
  the binding review and has an explicit disposition from a non-contributor. A
  later approval by the same objector is not an implicit disposition.

``build_record`` is pure: it takes the REST payloads and returns the record, so
it cannot dismiss, submit or edit a review. CI results are not an input, so a
green run can never stand in for independence. The ``disposed_by`` field is the
caller's statement; GitHub does not attest it.

Each disposition has exactly ``review_id``, ``disposition`` (one of
``DISPOSITIONS``), ``rationale`` and ``disposed_by``.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

SCHEMA = "review-binding/v1"
DISPOSITIONS = ("resolved", "withdrawn", "overruled", "not_blocking")
DISPOSITION_KEYS = frozenset({"review_id", "disposition", "rationale", "disposed_by"})
# A dismissal hides the original verdict, so it still needs an explanation.
OBJECTION_STATES = frozenset({"CHANGES_REQUESTED", "DISMISSED"})
_SHA_RE = re.compile(r"[0-9a-f]{40}")

Json = dict[str, Any]


class ReviewBindingError(ValueError):
    """The evidence is malformed or inconsistent; no verdict can be given."""


def _field(source: object, *path: str) -> Any:
    """Return a nested field, failing closed when any level is absent."""
    value = source
    for key in path:
        if not isinstance(value, dict) or value.get(key) is None:
            raise ReviewBindingError(f"missing field {'.'.join(path)!r}")
        value = value[key]
    return value


def _rows(source: object, key: str) -> list[Any]:
    value = _field(source, key)
    if not isinstance(value, list):
        raise ReviewBindingError(f"field {key!r} must be a list")
    return value


def _text(source: object, *path: str) -> str:
    value = _field(source, *path)
    if not isinstance(value, str) or not value.strip():
        raise ReviewBindingError(f"field {'.'.join(path)!r} must be non-empty text")
    return value


def _positive_int(source: object, *path: str) -> int:
    value = _field(source, *path)
    if type(value) is not int or value <= 0:
        raise ReviewBindingError(f"field {'.'.join(path)!r} must be a positive integer")
    return value


def _sha(source: object, *path: str) -> str:
    value = _text(source, *path)
    if not _SHA_RE.fullmatch(value):
        raise ReviewBindingError(f"{value!r} is not a full commit SHA")
    return value


def _timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ReviewBindingError(f"invalid timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        raise ReviewBindingError(f"timestamp {value!r} has no UTC offset")
    return parsed


def _identity(login: str) -> str:
    """Normalise a login: REST adds ``[bot]`` to App logins, GraphQL does not."""
    return login.strip().casefold().removesuffix("[bot]")


def _check_pull(snapshot: Json, repo: str, pr: int) -> str:
    """Return the head SHA once the snapshot is proven complete and on target."""
    pull = _field(snapshot, "pull")
    commits = _rows(snapshot, "commits")
    actual_repo = _text(pull, "base", "repo", "full_name")
    actual_pr = _positive_int(pull, "number")
    if actual_repo.casefold() != repo.casefold() or actual_pr != pr:
        raise ReviewBindingError(
            f"evidence is for {actual_repo}#{actual_pr}, not {repo}#{pr}"
        )
    # GitHub lists at most 250 commits; a partial list cannot prove independence.
    if len(commits) != _positive_int(pull, "commits"):
        raise ReviewBindingError("commit list is incomplete")
    head = _sha(pull, "head", "sha")
    if _sha(commits[-1], "sha") != head:
        raise ReviewBindingError("last listed commit is not the pull request head")
    return head


def _contributors(snapshot: Json) -> tuple[list[str], list[str]]:
    """Return contributor logins and the commits GitHub could not attribute."""
    logins = {_text(snapshot, "pull", "user", "login")}
    unattributed: list[str] = []
    for commit in snapshot["commits"]:
        users = [commit.get("author"), commit.get("committer")]
        if not all(users):
            unattributed.append(_sha(commit, "sha"))
        logins.update(_text(user, "login") for user in users if user)
    return sorted(logins), unattributed


def _index_dispositions(entries: object, objection_ids: set[int]) -> dict[int, Json]:
    """Validate dispositions and key them by the objection they answer."""
    if not isinstance(entries, list):
        raise ReviewBindingError("dispositions must be a JSON list")
    indexed: dict[int, Json] = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != DISPOSITION_KEYS:
            raise ReviewBindingError(
                f"a disposition needs exactly {sorted(DISPOSITION_KEYS)}"
            )
        review_id = _positive_int(entry, "review_id")
        if review_id not in objection_ids:
            raise ReviewBindingError(f"review {review_id} is not an objection")
        if review_id in indexed:
            raise ReviewBindingError(f"duplicate disposition for review {review_id}")
        if entry["disposition"] not in DISPOSITIONS:
            raise ReviewBindingError(f"disposition must be one of {DISPOSITIONS}")
        _text(entry, "rationale")
        _text(entry, "disposed_by")
        indexed[review_id] = dict(entry)
    return indexed


def _review_summary(review: Json) -> Json:
    return {
        "id": _positive_int(review, "id"),
        "reviewer": _text(review, "user", "login"),
        "state": _text(review, "state"),
        "reviewed_head": _sha(review, "commit_id"),
        "submitted_at": _text(review, "submitted_at"),
    }


def _objection_reason(
    objection: Json, binding_time: datetime, contributor_ids: set[str]
) -> tuple[str, str] | None:
    """Return why one objection still blocks the binding, if it does."""
    label = f"review {objection['review_id']} by {objection['reviewer']}"
    disposition = objection["disposition"]
    if _timestamp(objection["submitted_at"]) >= binding_time:
        return "later-objection", f"{label} was not before the binding review"
    if disposition is None:
        return "undisposed-objection", f"{label} has no explicit disposition"
    if _identity(disposition["disposed_by"]) in contributor_ids:
        return "disposition-not-independent", f"{label} was disposed by a contributor"
    return None


def build_record(
    snapshot: Json,
    dispositions: object,
    *,
    repo: str,
    pr: int,
    review_id: int,
) -> Json:
    """Return the binding record for ``review_id`` on ``repo``#``pr``.

    ``snapshot`` holds the REST ``pull``, ``commits`` and ``reviews`` payloads.
    Postcondition: ``bound`` is true exactly when ``reasons`` is empty.

    Raises:
        ReviewBindingError: The evidence is malformed, partial or off target.
    """
    head = _check_pull(snapshot, repo, pr)
    # A PENDING review is an unsubmitted draft visible only to its author.
    reviews = [
        _review_summary(review)
        for review in _rows(snapshot, "reviews")
        if _text(review, "state") != "PENDING"
    ]
    binding = next((review for review in reviews if review["id"] == review_id), None)
    if binding is None:
        raise ReviewBindingError(f"review {review_id} is not on {repo}#{pr}")
    others = [
        review
        for review in reviews
        if review["id"] != review_id and review["state"] in OBJECTION_STATES
    ]
    answers = _index_dispositions(dispositions, {review["id"] for review in others})
    objections = [
        {"review_id": review["id"], "disposition": answers.get(review["id"])}
        | {key: value for key, value in review.items() if key != "id"}
        for review in others
    ]
    contributors, unattributed = _contributors(snapshot)
    contributor_ids = {_identity(login) for login in contributors}
    is_contributor = _identity(binding["reviewer"]) in contributor_ids
    tip_time = _text(snapshot["commits"][-1], "commit", "committer", "date")
    binding_time = _timestamp(binding["submitted_at"])

    reasons: list[tuple[str, str]] = []
    if binding["state"] != "APPROVED":
        reasons.append(("not-approved", f"review state is {binding['state']}"))
    if binding["reviewed_head"] != head:
        reasons.append(("stale-head", f"reviewed {binding['reviewed_head']}"))
    if binding_time <= _timestamp(tip_time):
        reasons.append(("review-not-after-tip", f"tip was committed at {tip_time}"))
    if is_contributor:
        reasons.append(("not-independent", f"{binding['reviewer']} is a contributor"))
    if unattributed:
        detail = f"commits without a GitHub account: {', '.join(unattributed)}"
        reasons.append(("independence-unproven", detail))
    for objection in objections:
        reason = _objection_reason(objection, binding_time, contributor_ids)
        if reason is not None:
            reasons.append(reason)

    return {
        "schema": SCHEMA,
        "repository": repo,
        "pull_request": pr,
        "head": {"sha": head, "committed_at": tip_time},
        "review": binding,
        "independence": {
            "independent": not is_contributor and not unattributed,
            "contributors": contributors,
            "unattributed_commits": unattributed,
        },
        "objections": objections,
        "bound": not reasons,
        "reasons": [{"code": code, "detail": detail} for code, detail in reasons],
    }
