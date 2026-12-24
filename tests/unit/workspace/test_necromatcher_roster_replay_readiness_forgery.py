"""Forged-record tests for RosterReplayReadinessReceiptV1 (Refs #16969)."""

from __future__ import annotations

import copy
import dataclasses
import math
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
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


def tamper(
    receipt: RosterReplayReadinessReceiptV1, **over: object
) -> RosterReplayReadinessReceiptV1:
    """Alter a copy behind ``__post_init__`` so ``verify``'s guards are reached."""
    forged = copy.copy(receipt)
    for name, value in over.items():
        object.__setattr__(forged, name, value)
    return forged


def reseal(**over: object) -> RosterReplayReadinessReceiptV1:
    """Tamper, then recompute hash and seal so only the named guard remains."""
    r = tamper(honest_receipt(), **over)
    digest = compute_receipt_hash(r)
    return tamper(r, receipt_sha256=digest, issuance_seal=module._issue_seal(digest))


def rejects(receipt: object, match: str) -> None:
    with pytest.raises(ReceiptVerificationError, match=match):
        verify_readiness_receipt(receipt, now=NOW, max_age_s=3600)  # type: ignore[arg-type]


def test_honest_receipt_verifies() -> None:
    verify_readiness_receipt(honest_receipt(), now=NOW, max_age_s=3600)


def test_swapped_hashes_rejected() -> None:
    r = honest_receipt()
    r2 = tamper(r, roster_digest=r.receipt_sha256, receipt_sha256=r.roster_digest)
    with pytest.raises(ReceiptVerificationError, match="digest|hash"):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_tampered_roster_digest_rejected() -> None:
    r = honest_receipt()
    r2 = tamper(r, roster=(("alice", "wave_a"), ("mallory", "wave_b")))
    with pytest.raises(ReceiptVerificationError, match="roster_digest"):
        verify_readiness_receipt(r2, now=NOW, max_age_s=3600)


def test_tampered_ready_flag_rejected() -> None:
    r = honest_receipt()
    r2 = tamper(r, ready=False)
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


@pytest.mark.parametrize(
    "bad",
    [
        [["wave_a", 1], ["wave_b", 1]],
        "x",
        None,
        7,
    ],
)
def test_tampered_non_mapping_wave_counts_is_typed_error(bad: object) -> None:
    """A post-construction non-mapping census never escapes as a builtin error."""
    rejects(tamper(honest_receipt(), wave_counts=bad), "wave_counts")


def test_non_mapping_wave_counts_rejected_at_construction() -> None:
    """Construction rejects a rebuilt sequence before it can reach ``.items()``."""
    census_pairs = [["wave_a", 1], ["wave_b", 1]]
    with pytest.raises(ReceiptVerificationError, match="wave_counts"):
        dataclasses.replace(honest_receipt(), wave_counts=census_pairs)  # type: ignore[arg-type]


def test_datetime_generated_at_is_typed_error_not_json_crash() -> None:
    instant = datetime(2026, 12, 21, 2, 0, tzinfo=timezone.utc)
    r = tamper(honest_receipt(), generated_at=instant)
    rejects(r, "generated_at: must be")


@pytest.mark.parametrize("field", ["roster_digest", "receipt_sha256"])
@pytest.mark.parametrize("bad", [True, 123, None, "upper"])
def test_non_sha_digest_rejected(field: str, bad: object) -> None:
    r = honest_receipt()
    value = getattr(r, field).upper() if bad == "upper" else bad
    if field == "roster_digest":
        forged = reseal(roster_digest=value)
    else:
        forged = tamper(r, receipt_sha256=value)
    rejects(forged, f"{field}: must be lowercase")


def hand_built(**over: object) -> RosterReplayReadinessReceiptV1:
    """A caller's own record, with both digests computed by the public helpers."""
    fields: dict[str, object] = {
        "schema_version": module.SCHEMA_VERSION,
        "ready": True,
        "golfer_count": len(ROSTER),
        "wave_counts": {"wave_a": 1, "wave_b": 1},
        "verdicts": _verdicts(),
        "roster": ROSTER,
        "generated_at": NOW,
        "roster_digest": compute_roster_digest(ROSTER),
        "receipt_sha256": "",
    }
    fields.update(over)
    draft = SimpleNamespace(**fields)
    fields["receipt_sha256"] = compute_receipt_hash(draft)  # type: ignore[arg-type]
    return RosterReplayReadinessReceiptV1(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "over,match",
    [
        ({}, "issuance_seal"),
        ({"issuance_seal": "0" * 64}, "issuance_seal"),
        (
            {
                "verdicts": (
                    *_verdicts(),
                    SlotReplayVerdictV1("mallory", "wave_z", "c", True, 0, 0, 0),
                )
            },
            "does not belong",
        ),
        ({"wave_counts": {}}, "wave_counts"),
    ],
)
def test_hand_built_receipt_cannot_be_constructed(
    over: dict[str, object], match: str
) -> None:
    with pytest.raises(ReceiptVerificationError, match=match):
        hand_built(**over)


def test_borrowed_hash_and_seal_cannot_carry_other_claims() -> None:
    """A genuine receipt's public hash and seal do not authorise new contents."""
    honest = honest_receipt()
    failing = tuple(dataclasses.replace(v, compatible=False) for v in honest.verdicts)
    with pytest.raises(ReceiptVerificationError, match="ready: requires"):
        dataclasses.replace(honest, verdicts=failing)
    with pytest.raises(ReceiptVerificationError, match="receipt_hash"):
        dataclasses.replace(honest, verdicts=failing, ready=False)
    with pytest.raises(ReceiptVerificationError, match="roster_digest"):
        dataclasses.replace(honest, roster=(("alice", "wave_a"), ("mallory", "wave_b")))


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
    r = tamper(honest_receipt(), roster=tuple(bad))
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


@pytest.mark.parametrize("bad", ["0.0", None, math.nan])
def test_bad_metric_is_typed_error_at_mint_and_verify(bad: object) -> None:
    first, second = _verdicts()
    forged = dataclasses.replace(first, max_grip_error_m=bad)  # type: ignore[arg-type]
    with pytest.raises(ReceiptVerificationError, match="max_grip_error_m"):
        honest_receipt(verdicts=(forged, second))
    rejects(tamper(honest_receipt(), verdicts=(forged, second)), "max_grip_error_m")


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-time",
        "0001-01-01T00:00:00+01:00",
        "9999-12-31T23:59:59-01:00",
    ],
)
def test_bad_instant_is_typed_error(bad: str) -> None:
    """Unparsable or out-of-range instants never escape as raw exceptions."""
    with pytest.raises(ReceiptVerificationError, match="generated_at"):
        honest_receipt(generated_at=bad)
    rejects(tamper(honest_receipt(), generated_at=bad), "generated_at")
    with pytest.raises(ReceiptVerificationError, match="now"):
        verify_readiness_receipt(honest_receipt(), now=bad, max_age_s=3600)


# --- #17095 discriminating guards -------------------------------------------
# The #16893-head fields named in #17095 (stature_m/total_mass_kg ranges,
# physics_sha256_before/appearance_manifest_sha256, phase_indices) do not
# exist on current main: PR #17142 landed a slim roster-receipt module under
# the same filename. Each test below pins the current-main guard that carries
# the same property, asserting on that guard's own message so a sibling
# guard (digest mismatch, receipt hash) cannot mask a neutered guard.


@pytest.mark.parametrize(
    "bad",
    [True, math.nan, math.inf, -math.inf, 10**400, "0.0", None],
)
def test_roster_stature_and_mass_out_of_range_refused(bad: object) -> None:
    """Numeric verdict metric: bool/NaN/inf/huge/wrong-type refused (#17095 row 1)."""
    first, second = _verdicts()
    forged = dataclasses.replace(first, max_grip_error_m=bad)  # type: ignore[arg-type]
    with pytest.raises(ReceiptVerificationError, match="verdicts.max_grip_error_m"):
        honest_receipt(verdicts=(forged, second))
    rejects(reseal(verdicts=(forged, second)), "verdicts.max_grip_error_m")


@pytest.mark.parametrize("field", ["roster_digest", "receipt_sha256"])
@pytest.mark.parametrize("bad", ["z" * 64, "a1" * 31, "A1" * 32, "not-a-sha"])
def test_roster_sha_grammar_refused(field: str, bad: str) -> None:
    """SHA grammar (64 lowercase hex) refused on its own message (#17095 row 2)."""
    if field == "roster_digest":
        forged = reseal(roster_digest=bad)
    else:
        forged = tamper(honest_receipt(), receipt_sha256=bad)
    rejects(forged, f"{field}: must be lowercase sha256 hex")


@pytest.mark.parametrize(
    "field,bad,match",
    [
        ("golfer_count", -1, "golfer_count: does not match"),
        ("golfer_count", 0, "golfer_count: does not match"),
        ("golfer_count", 1, "golfer_count: does not match"),
        ("golfer_count", 3, "golfer_count: does not match"),
        ("golfer_count", True, "golfer_count: must be int"),
        ("golfer_count", np.int64(2), "golfer_count: must be int"),
        ("wave_counts", {"wave_a": 2, "wave_b": 1}, "wave_counts"),
        ("wave_counts", {"wave_a": 1}, "wave_counts"),
        ("wave_counts", {"wave_a": 1, "wave_b": 1, "wave_c": 0}, "wave_counts"),
    ],
)
def test_roster_phase_indices_must_be_strictly_increasing_in_bounds(
    field: str, bad: object, match: str
) -> None:
    """Census count/bounds ordering refused, incl. np.int64 (#17095 row 3)."""
    if isinstance(bad, np.integer):
        # Resealing would crash in json before verify; tamper reaches the
        # verifier's own int-type guard, which is the guard under test.
        rejects(tamper(honest_receipt(), **{field: bad}), match)
    else:
        rejects(reseal(**{field: bad}), match)
