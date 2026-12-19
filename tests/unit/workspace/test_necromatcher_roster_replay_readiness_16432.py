"""Failing-first offline TDD suite for NecroMatcher 19-golfer replay readiness (#16432)."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.workspace.necromatcher_roster_replay_readiness import (
    GolferPeriodSlotV1,
    KinematicReplayClipV1,
    PhysicsImmutabilityError,
    ReplayCompatibilityError,
    RosterHonestyContractError,
    RosterReplayReadinessError,
    evaluate_golfer_replay_compatibility,
    evaluate_roster_replay_readiness,
)

pytestmark = pytest.mark.unit

SHA_PHYS = "a1" * 32
SHA_DROP = "b2" * 32
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _make_replay_clip(
    nq: int = 52, handedness: str = "right_handed"
) -> KinematicReplayClipV1:
    n_t = 30
    qpos = np.zeros((n_t, nq))
    qpos[:, 2] = np.linspace(0.91, 0.94, n_t)
    qpos[:, 3] = 1.0
    qpos[8, 7:11] = [0.45, 0.30, -0.20, 0.25]
    qpos[14, 7:11] = [0.20, 0.10, 0.15, -0.05]
    qpos[19, 7:11] = [-0.15, -0.10, 0.30, -0.20]
    qpos[29, 7:11] = [-0.55, -0.35, 0.45, -0.40]
    return KinematicReplayClipV1(
        "driver-replay-16499-rh",
        "z_up_rh",
        "SI",
        handedness,
        False,
        np.linspace(0.0, 1.50, n_t),
        qpos,
        np.full(nq - 7, -1.50),
        np.full(nq - 7, 1.50),
        (0, 8, 14, 19, 29),
        np.full(n_t, 0.004),
        np.full(n_t, 0.005),
        np.full(n_t, 0.095),
    )


def _make_slot(idx: int) -> GolferPeriodSlotV1:
    eras = (1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020)
    moe = idx == 18
    note = "1950s-1990s historical mass estimate; direct scale record absent."
    wave = "wave_a" if idx < 7 else "wave_b" if idx < 15 else "wave_c"
    return GolferPeriodSlotV1(
        "moe-norman" if moe else f"golfer-{idx + 1:02d}-period",
        wave,
        1960 if moe else eras[idx % len(eras)],
        "right_handed",
        1.73 if moe else 1.78,
        84.0 if moe else 77.6,
        52 if (moe or idx % 2 == 0) else 44,
        "de_leva_1996_table4",
        "unmeasured_historical_estimate" if moe else "measured_direct",
        not moe,
        "model_scenario" if moe else "derived",
        note if moe else "",
        SHA_DROP,
        SHA_PHYS,
        SHA_PHYS,
        f"manifests/necromatcher/{'moe-norman/rev1' if moe else f'golfer-{idx + 1:02d}'}/MANIFEST.json",
    )


def test_ac01_ac02_full_19_golfer_roster_passes_and_preserves_buffers() -> None:
    slots = tuple(_make_slot(i) for i in range(19))
    clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in slots}
    q0_copy = clips["golfer-01-period"].qpos.copy()
    r = evaluate_roster_replay_readiness(slots, clips, require_full_roster=True)
    assert r.ready is True and r.golfer_count == 19
    assert r.wave_counts == {"wave_a": 7, "wave_b": 8, "wave_c": 4}
    assert len(r.receipt_sha256) == 64
    assert np.array_equal(clips["golfer-01-period"].qpos, q0_copy)
    assert "moe-norman" in json.dumps(r.to_dict(), allow_nan=False)
    with pytest.raises(RosterReplayReadinessError, match="19"):
        evaluate_roster_replay_readiness(slots[:18], clips, require_full_roster=True)


def test_ac02_ac03_rejects_bad_nq_quat_grip_saturation_and_collapse() -> None:
    slot, ev = _make_slot(0), evaluate_golfer_replay_compatibility
    with pytest.raises(ReplayCompatibilityError, match="nq"):
        ev(slot, _make_replay_clip(nq=44))
    bad_quat = _make_replay_clip(nq=52)
    bad_quat.qpos[5, 3:7] = [0.2, 0.0, 0.0, 0.0]
    with pytest.raises(ReplayCompatibilityError, match="quaternion"):
        ev(slot, bad_quat)
    saturated = _make_replay_clip(nq=52)
    saturated.qpos[:, 12] = 1.50
    with pytest.raises(ReplayCompatibilityError, match="saturation|clamp"):
        ev(slot, saturated)
    detached = _make_replay_clip(nq=52)
    detached.trail_grip_error_m[19] = 0.022
    with pytest.raises(ReplayCompatibilityError, match="trail_grip"):
        ev(slot, detached)


def test_ac04_rejects_physics_mutation_unhonest_historical_and_handedness() -> None:
    slot, clip, raises = _make_slot(0), _make_replay_clip(nq=52), pytest.raises
    rep, ev = dataclasses.replace, evaluate_golfer_replay_compatibility
    with raises(PhysicsImmutabilityError, match="physics_sha256"):
        ev(rep(slot, physics_sha256_after=SHA_DROP), clip)
    with raises(RosterHonestyContractError, match="unmeasured_historical_estimate"):
        ev(rep(_make_slot(18), anatomy_qualified=True), clip)
    with raises(ReplayCompatibilityError, match="handedness"):
        ev(rep(slot, handedness="left_handed"), clip)


def test_ac05_rejects_bool_nan_empty_sha_and_local_paths() -> None:
    slot, clip = _make_slot(0), _make_replay_clip(nq=52)
    rep, ev = dataclasses.replace, evaluate_golfer_replay_compatibility
    with pytest.raises(RosterReplayReadinessError, match="bool"):
        ev(rep(slot, stature_m=True), clip)
    bad_nan = _make_replay_clip(nq=52)
    bad_nan.lead_grip_error_m[3] = np.nan
    with pytest.raises(RosterReplayReadinessError, match="finite"):
        ev(slot, bad_nan)
    with pytest.raises(RosterReplayReadinessError, match="empty|sha256"):
        ev(rep(slot, physics_sha256_before=EMPTY_SHA), clip)
    with pytest.raises(RosterReplayReadinessError, match="path"):
        ev(rep(slot, manifest_rel_path=r"C:\Users\dev\m.json"), clip)


def test_full_roster_rejects_wrong_wave_split() -> None:
    slots = tuple(_make_slot(i) for i in range(19))
    clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in slots}
    wrong = tuple(
        dataclasses.replace(
            s, wave_id="wave_a" if i < 6 else "wave_b" if i < 12 else "wave_c"
        )
        for i, s in enumerate(slots)
    )
    with pytest.raises(RosterReplayReadinessError, match="wave"):
        evaluate_roster_replay_readiness(wrong, clips, require_full_roster=True)


def test_rejects_bool_valued_object_array() -> None:
    slot = _make_slot(0)
    clip = dataclasses.replace(
        _make_replay_clip(nq=52),
        times_s=np.array([True] * 30, dtype=object),
    )
    with pytest.raises(RosterReplayReadinessError, match="bool"):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_accepts_np_bool_mirrored_retarget_flag() -> None:
    slot = dataclasses.replace(_make_slot(0), handedness="left_handed")
    clip = dataclasses.replace(
        _make_replay_clip(nq=52), mirrored_retarget_verified=np.bool_(True)
    )
    verdict = evaluate_golfer_replay_compatibility(slot, clip)
    assert verdict.compatible is True


def _with(slot: GolferPeriodSlotV1, **changes: Any) -> GolferPeriodSlotV1:
    """Return ``slot`` with ``changes`` applied (typed ``Any`` so bad values can be injected)."""
    return dataclasses.replace(slot, **changes)


@pytest.mark.parametrize("field", ["times_s", "lead_grip_error_m"])
def test_plain_list_with_leading_bool_is_refused(field: str) -> None:
    slot, clip = _make_slot(0), _make_replay_clip(nq=52)
    plain = getattr(clip, field).tolist()
    plain[0] = False
    bad = dataclasses.replace(clip, **{field: plain})
    with pytest.raises(RosterReplayReadinessError, match="bool"):
        evaluate_golfer_replay_compatibility(slot, bad)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("mass_provenance", "made_up"),
        ("mass_provenance", "unmeasured_historical_estimat"),
        ("mass_provenance", ""),
        ("provenance_badge", ""),
        ("provenance_badge", "trust_me"),
    ],
)
def test_honesty_rule_fails_closed_on_unknown_provenance(field: str, bad: str) -> None:
    slot = _with(_make_slot(18), **{field: bad})
    with pytest.raises(RosterHonestyContractError):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


@pytest.mark.parametrize(
    "field, bad",
    [
        ("golfer_slug", 7),
        ("wave_id", None),
        ("handedness", 3.0),
        ("uncertainty_note", None),
        ("provenance_badge", b"derived"),
        ("manifest_rel_path", 5),
        ("anatomy_qualified", 1),
        ("era_decade", 1990.0),
        ("expected_nq", ["x"]),
    ],
)
def test_slot_fields_have_typed_contract_errors(field: str, bad: object) -> None:
    slot = _with(_make_slot(18), **{field: bad})
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


def test_huge_integer_scalar_is_a_contract_error_not_overflow() -> None:
    slot = _with(_make_slot(0), stature_m=10**400)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


def test_roster_entry_point_validates_slot_before_seen_lookup() -> None:
    bad_slot = _with(_make_slot(0), golfer_slug=["x"])
    clips: dict[str, Any] = {}
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness([bad_slot], clips, require_full_roster=False)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("clip_id", None),
        ("frame_id", ["z_up_rh"]),
        ("units", 42),
        ("handedness", ["x"]),
        ("phase_indices", None),
        ("phase_indices", [0, 8, 14, 19, 29]),
    ],
)
def test_clip_fields_have_typed_contract_errors(field: str, bad: object) -> None:
    slot = _make_slot(0)
    changes: dict[str, Any] = {field: bad}
    clip = dataclasses.replace(_make_replay_clip(nq=52), **changes)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_argument_type_guards_raise_contract_error() -> None:
    slot, clip = _make_slot(0), _make_replay_clip(nq=52)
    bad_slot_dict: Any = {"golfer_slug": slot.golfer_slug}
    bad_none: Any = None
    bad_slots_dict: Any = {slot.golfer_slug: slot}
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(bad_slot_dict, clip)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, bad_none)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(
            [bad_slot_dict], {slot.golfer_slug: clip}, require_full_roster=False
        )
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(
            bad_none, {slot.golfer_slug: clip}, require_full_roster=False
        )
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(
            bad_slots_dict, {slot.golfer_slug: clip}, require_full_roster=False
        )
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness([slot], bad_none, require_full_roster=False)


@pytest.mark.parametrize(
    "field, ragged",
    [
        ("times_s", [[0.0, 1.0], [2.0]]),
        ("qpos", [[0.0, 1.0], [2.0]]),
        ("lead_grip_error_m", [[0.0], [0.0, 0.0]]),
    ],
)
def test_ragged_array_raises_contract_error(field: str, ragged: object) -> None:
    slot = _make_slot(0)
    changes: dict[str, Any] = {field: ragged}
    clip = dataclasses.replace(_make_replay_clip(nq=52), **changes)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


@pytest.mark.parametrize("bad_flag", [None, 0, 0.0, "", 1, "no"])
def test_non_bool_require_full_roster_raises_contract_error(bad_flag: Any) -> None:
    slot, clip = _make_slot(0), _make_replay_clip(nq=52)
    with pytest.raises(RosterReplayReadinessError, match="bool"):
        evaluate_roster_replay_readiness(
            [slot], {slot.golfer_slug: clip}, require_full_roster=bad_flag
        )


def test_deeply_nested_list_raises_contract_error_not_recursion() -> None:
    slot = _make_slot(0)
    nested: Any = 0.0
    for _ in range(5000):
        nested = [nested]
    clip = dataclasses.replace(_make_replay_clip(nq=52), times_s=nested)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_self_referencing_list_raises_contract_error_not_hang() -> None:
    slot = _make_slot(0)
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    changes: dict[str, Any] = {"times_s": cyclic}
    clip = dataclasses.replace(_make_replay_clip(nq=52), **changes)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)
