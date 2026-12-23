"""Forged-record tests for RosterReplayReadinessReceiptV1 (Refs #16969)."""

from __future__ import annotations

import copy
import dataclasses
import math

import pytest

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
    "field,bad",
    [
        ("roster_digest", True),
        ("roster_digest", 123),
        ("receipt_sha256", None),
        ("generated_at", 1724000000),
        ("generated_at", None),
        ("roster", [["a"]]),
        ("ready", 1),
        ("golfer_count", True),
        ("golfer_count", 999),
    ],
)
def test_wrong_types_rejected(field: str, bad: object) -> None:
    r = dataclasses.replace(honest_receipt(), **{field: bad})  # type: ignore[arg-type]
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(r, now=NOW, max_age_s=3600)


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
    r = honest_receipt()
    bad: list[object] = list(r.roster)
    bad.append(bad)
    r2 = dataclasses.replace(r, roster=tuple(bad))  # type: ignore[arg-type]
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_verification_does_not_mutate_receipt() -> None:
    r = honest_receipt()
    before = copy.deepcopy(r.to_dict())
    verify_readiness_receipt(r, now=NOW, max_age_s=3600)
    assert r.to_dict() == before


def test_uppercase_hex_digest_rejected() -> None:
    r = honest_receipt()
    r2 = dataclasses.replace(r, roster_digest=r.roster_digest.upper())
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_non_finite_verdict_metric_rejected() -> None:
    r = honest_receipt()
    bad_verdict = dataclasses.replace(r.verdicts[0], max_grip_error_m=math.inf)
    r2 = dataclasses.replace(r, verdicts=(bad_verdict, *r.verdicts[1:]))
    with pytest.raises(ReceiptVerificationError):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_helpers_are_domain_separated() -> None:
    r = honest_receipt()
    assert compute_roster_digest(r.roster) == r.roster_digest
    assert compute_receipt_hash(r) == r.receipt_sha256
    assert r.roster_digest != r.receipt_sha256
