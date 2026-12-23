"""Forged-record tests for RosterReplayReadinessReceiptV1 (Refs #16969)."""

from __future__ import annotations

import copy
import dataclasses
import math
from datetime import datetime, timezone

import pytest

from src.shared.python.workspace import (
    necromatcher_roster_replay_readiness as module,
)
from src.shared.python.workspace.necromatcher_roster_replay_readiness import (
    ReceiptVerificationError,
    RosterReplayReadinessReceiptV1,
    SlotReplayVerdictV1,
    compute_receipt_hash,
    compute_roster_digest,
    mint_readiness_receipt,
    verify_readiness_receipt,
)

pytestmark = pytest.mark.unit

NOW = "2026-12-21T02:00:00Z"
ROSTER = (("alice", "wave_a"), ("bob", "wave_b"))


def _verdicts() -> tuple[SlotReplayVerdictV1, ...]:
    return (
        SlotReplayVerdictV1("alice", "wave_a", "clip-a", True, 0.0, 0.0, 0.0),
        SlotReplayVerdictV1("bob", "wave_b", "clip-b", True, 0.0, 0.0, 0.0),
    )


def honest_receipt(**over: object) -> RosterReplayReadinessReceiptV1:
    kwargs: dict[str, object] = {
        "roster": ROSTER,
        "verdicts": _verdicts(),
        "ready": True,
        "generated_at": NOW,
    }
    kwargs.update(over)
    return mint_readiness_receipt(**kwargs)  # type: ignore[arg-type]


def reseal(**over: object) -> RosterReplayReadinessReceiptV1:
    """Tamper, then recompute hash and seal so only the named guard remains."""
    r = dataclasses.replace(honest_receipt(), **over)  # type: ignore[arg-type]
    digest = compute_receipt_hash(r)
    return dataclasses.replace(
        r, receipt_sha256=digest, issuance_seal=module._issue_seal(digest)
    )


def rejects(receipt: object, match: str) -> None:
    with pytest.raises(ReceiptVerificationError, match=match):
        verify_readiness_receipt(receipt, now=NOW, max_age_s=3600)  # type: ignore[arg-type]


def test_honest_receipt_verifies() -> None:
    verify_readiness_receipt(honest_receipt(), now=NOW, max_age_s=3600)


def test_swapped_hashes_rejected() -> None:
    r = honest_receipt()
    r2 = dataclasses.replace(
        r, roster_digest=r.receipt_sha256, receipt_sha256=r.roster_digest
    )
    with pytest.raises(ReceiptVerificationError, match="digest|hash"):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_tampered_roster_digest_rejected() -> None:
    r = honest_receipt()
    r2 = dataclasses.replace(r, roster=(("alice", "wave_a"), ("mallory", "wave_b")))
    with pytest.raises(ReceiptVerificationError, match="roster_digest"):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_tampered_ready_flag_rejected() -> None:
    r = honest_receipt()
    r2 = dataclasses.replace(r, ready=False)
    with pytest.raises(ReceiptVerificationError, match="receipt_hash|receipt_sha256"):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_stale_generated_at_rejected() -> None:
    with pytest.raises(ReceiptVerificationError, match="stale|generated_at"):
        verify_readiness_receipt(
            honest_receipt(), now="2026-12-21T05:00:01Z", max_age_s=3600
        )


def test_future_generated_at_rejected() -> None:
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(
            honest_receipt(), now="2026-12-21T01:00:00Z", max_age_s=3600
        )


@pytest.mark.parametrize(
    "field,bad,match",
    [
        ("schema_version", "other/9", "schema_version"),
        ("ready", 1, "ready: must be bool"),
        ("golfer_count", 2.0, "golfer_count: must be int"),
        ("golfer_count", 999, "golfer_count: does not match"),
        ("wave_counts", {}, "wave_counts"),
        ("wave_counts", {"wave_a": True, "wave_b": 1}, "wave_counts"),
        ("roster", [["a"]], "roster: entry"),
        ("roster_digest", "0" * 64, "roster_digest: mismatch"),
        ("generated_at", 1724000000, "generated_at: must be"),
        ("generated_at", None, "generated_at: must be"),
    ],
)
def test_resealed_bad_field_rejected(field: str, bad: object, match: str) -> None:
    rejects(reseal(**{field: bad}), match)


def test_datetime_generated_at_is_typed_error_not_json_crash() -> None:
    instant = datetime(2026, 12, 21, 2, 0, tzinfo=timezone.utc)
    r = dataclasses.replace(honest_receipt(), generated_at=instant)  # type: ignore[arg-type]
    rejects(r, "generated_at: must be")


@pytest.mark.parametrize("field", ["roster_digest", "receipt_sha256"])
@pytest.mark.parametrize("bad", [True, 123, None, "upper"])
def test_non_sha_digest_rejected(field: str, bad: object) -> None:
    r = honest_receipt()
    value = getattr(r, field).upper() if bad == "upper" else bad
    if field == "roster_digest":
        forged = reseal(roster_digest=value)
    else:
        forged = dataclasses.replace(r, receipt_sha256=value)  # type: ignore[arg-type]
    rejects(forged, f"{field}: must be lowercase")


def test_hand_built_receipt_rejected() -> None:
    honest = honest_receipt()
    forged = RosterReplayReadinessReceiptV1(
        **honest.to_dict()
        | {  # type: ignore[arg-type]
            "verdicts": honest.verdicts,
            "roster": honest.roster,
        }
    )
    assert compute_receipt_hash(forged) == forged.receipt_sha256
    rejects(forged, "issuance_seal")


@pytest.mark.parametrize(
    "over,match",
    [
        (
            {"verdicts": (dataclasses.replace(_verdicts()[0], compatible=False),)},
            "ready: requires",
        ),
        ({"verdicts": _verdicts()[:1]}, "ready: requires"),
        (
            {
                "verdicts": (
                    dataclasses.replace(_verdicts()[0], golfer_slug="mallory"),
                ),
                "ready": False,
            },
            "does not belong",
        ),
    ],
)
def test_inconsistent_verdicts_rejected(over: dict[str, object], match: str) -> None:
    rejects(reseal(**over), match)
    with pytest.raises(ReceiptVerificationError, match=match):
        honest_receipt(**over)


@pytest.mark.parametrize(
    "field,bad,match",
    [
        ("max_grip_error_m", math.inf, "must be finite"),
        ("max_grip_error_m", 10**400, "exceeds float range"),
        ("clip_id", 7, "clip_id: must be str"),
    ],
)
def test_bad_verdict_value_rejected(field: str, bad: object, match: str) -> None:
    first, second = _verdicts()
    forged = dataclasses.replace(first, **{field: bad})  # type: ignore[arg-type]
    rejects(reseal(verdicts=(forged, second)), match)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("compatible", 1),
        ("max_grip_error_m", "0.0"),
        ("golfer_slug", 7),
    ],
)
def test_non_typed_verdict_field_rejected(field: str, bad: object) -> None:
    """A resealed verdict field of the wrong type is a typed error, not a crash."""
    first, second = _verdicts()
    forged = dataclasses.replace(first, **{field: bad})  # type: ignore[arg-type]
    rejects(reseal(verdicts=(forged, second)), "verdicts")


def test_non_str_roster_slug_rejected() -> None:
    """A resealed roster whose slug is not str is a typed error, not a digest."""
    forged = ((7, "wave_a"), ("bob", "wave_b"))
    rejects(reseal(roster=forged), "slug and wave must be str")


def test_non_receipt_rejected_by_name() -> None:
    """The receipt type is checked before its arguments are validated."""
    rejects({"ready": True}, "receipt")
    with pytest.raises(ReceiptVerificationError, match="receipt"):
        verify_readiness_receipt("not-a-receipt", now=NOW, max_age_s=-1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_max_age", [float("nan"), float("inf"), True, 0, -1, "3600"]
)
def test_bad_max_age_rejected(bad_max_age: object) -> None:
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(honest_receipt(), now=NOW, max_age_s=bad_max_age)  # type: ignore[arg-type]


def test_bad_now_rejected() -> None:
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(honest_receipt(), now=1724000000, max_age_s=3600)  # type: ignore[arg-type]
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(honest_receipt(), now="not-a-time", max_age_s=3600)


def test_cyclic_roster_rejected_not_recursion_error() -> None:
    bad: list[object] = list(ROSTER)
    bad.append(bad)
    r = dataclasses.replace(honest_receipt(), roster=tuple(bad))  # type: ignore[arg-type]
    rejects(r, "roster: entry")


def test_verification_does_not_mutate_receipt() -> None:
    r = honest_receipt()
    before = copy.deepcopy(r.to_dict())
    verify_readiness_receipt(r, now=NOW, max_age_s=3600)
    assert r.to_dict() == before


def test_helpers_are_domain_separated() -> None:
    r = honest_receipt()
    assert compute_roster_digest(r.roster) == r.roster_digest
    assert compute_receipt_hash(r) == r.receipt_sha256
    assert r.roster_digest != r.receipt_sha256
