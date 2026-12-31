"""Failing-first offline TDD suite for NecroMatcher 19-golfer replay readiness (#16432)."""

from __future__ import annotations

import dataclasses
import json
import math
from collections import deque
from collections.abc import Sequence as AbcSequence
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.workspace.necromatcher_roster_replay_readiness import (
    GolferPeriodSlotV1,
    KinematicReplayClipV1,
    PhysicsImmutabilityError,
    ReplayCompatibilityError,
    RosterHonestyContractError,
    RosterReplayReadinessError,
    RosterReplayReadinessReceiptV1,
    evaluate_golfer_replay_compatibility,
    evaluate_roster_replay_readiness,
)

pytestmark = pytest.mark.unit

SHA_PHYS = "a1" * 32
SHA_DROP = "b2" * 32
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
# Fixed evaluation instant so receipt hashes are reproducible in tests.
_EVAL_AT = "2026-12-23T00:00:00Z"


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
    with pytest.raises(RosterReplayReadinessError, match="empty"):
        ev(
            rep(
                slot,
                physics_sha256_before=EMPTY_SHA,
                physics_sha256_after=EMPTY_SHA,
            ),
            clip,
        )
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


def _make_clip(changes: dict[str, Any]) -> KinematicReplayClipV1:
    """Return the canonical 52-DOF replay clip with ``changes`` applied."""
    return dataclasses.replace(_make_replay_clip(nq=52), **changes)


@pytest.mark.parametrize(
    "bad_arr",
    [
        deque([False] + [0.004] * 29),
        np.full(30, 0.004 + 25.0j),
        ["0.004"] * 30,
        {0.004, 0.005},
        np.fromiter(([True] for _ in range(30)), dtype=object, count=30),
    ],
)
def test_audit_p0_1_req_arr_refuses_bool_deque_complex_str_set_and_object_payloads(
    bad_arr: object,
) -> None:
    slot = _make_slot(0)
    clip = _make_clip({"lead_grip_error_m": bad_arr})
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


class _PlainSequence(AbcSequence):
    """Generic read-only Sequence view (not a list, tuple, set or deque)."""

    def __init__(self, items: tuple[Any, ...]) -> None:
        self._items = items

    def __getitem__(self, index: Any) -> Any:
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)


def test_audit_p0_1_generic_sequence_bool_cannot_bypass_the_bool_guard() -> None:
    slot = _make_slot(0)
    smuggled = _PlainSequence((False, *(0.004,) * 29))
    with pytest.raises(RosterReplayReadinessError, match="bool"):
        evaluate_golfer_replay_compatibility(
            slot, _make_clip({"lead_grip_error_m": smuggled})
        )


def test_audit_p0_1_generic_sequence_of_floats_is_still_accepted() -> None:
    slot = _make_slot(0)
    clean = _PlainSequence((0.004,) * 30)
    verdict = evaluate_golfer_replay_compatibility(
        slot, _make_clip({"lead_grip_error_m": clean})
    )
    assert verdict.compatible is True


def test_audit_p0_2_refuses_negative_grip_bool_phase_indices_and_overflowing_time_span() -> (
    None
):
    slot = _make_slot(0)
    negative_grip = _make_clip({"lead_grip_error_m": np.full(30, -1.0)})
    with pytest.raises(ReplayCompatibilityError):
        evaluate_golfer_replay_compatibility(slot, negative_grip)
    bool_phases = _make_clip({"phase_indices": (False, True, 14, 19, 29)})
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, bool_phases)
    inf_span = _make_clip({"times_s": np.linspace(-1e308, 1e308, 30)})
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, inf_span)


def test_audit_p0_2_refuses_overflowing_joint_limit_span() -> None:
    slot = _make_slot(0)
    clip = _make_clip(
        {
            "jnt_min_rad": np.full(45, -1e308),
            "jnt_max_rad": np.full(45, 1e308),
        }
    )
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


@pytest.mark.parametrize(
    "bad_path",
    [
        "~/Dropbox/moe-norman/MANIFEST.json",
        "$HOME/necromatcher/MANIFEST.json",
        "%USERPROFILE%/necromatcher/MANIFEST.json",
        "FILE:///tmp/MANIFEST.json",
        "manifests\\necromatcher\\MANIFEST.json",
        "manifests/moe\x00/MANIFEST.json",
        "rel/users/dev/MANIFEST.json",
        ".",
        "manifests/./MANIFEST.json",
    ],
)
def test_audit_p1_1_rel_path_refuses_home_uri_backslash_nul_dot_and_user_segments(
    bad_path: str,
) -> None:
    slot = _with(_make_slot(0), manifest_rel_path=bad_path)
    with pytest.raises(RosterReplayReadinessError, match="path"):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


def test_audit_p1_2_roster_refuses_missing_orphan_and_non_str_clip_keys() -> None:
    slots = tuple(_make_slot(i) for i in range(19))
    clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in slots}
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(slots, {}, require_full_roster=True)
    orphan = {**clips, "orphan-golfer": _make_replay_clip(nq=52)}
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(slots, orphan, require_full_roster=True)
    bad_key: Any = {**clips, 7: _make_replay_clip(nq=52)}
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(slots, bad_key, require_full_roster=True)


def test_audit_p1_2_refuses_non_kebab_golfer_slug() -> None:
    slot = _with(_make_slot(0), golfer_slug="Tiger Woods")
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


def test_audit_p1_2_wave_counts_are_immutable_and_still_serialize() -> None:
    slots = tuple(_make_slot(i) for i in range(19))
    clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in slots}
    receipt = evaluate_roster_replay_readiness(slots, clips, require_full_roster=True)
    sealed: Any = receipt.wave_counts
    with pytest.raises(TypeError):
        sealed["wave_a"] = 999
    payload = json.loads(json.dumps(receipt.to_dict(), allow_nan=False))
    assert payload["wave_counts"] == {"wave_a": 7, "wave_b": 8, "wave_c": 4}


class _SlotSequence(AbcSequence):
    """Minimal read-only Sequence view over slots (not a list or tuple)."""

    def __init__(self, items: tuple[GolferPeriodSlotV1, ...]) -> None:
        self._items = items

    def __getitem__(self, index: Any) -> Any:
        return self._items[index]

    def __len__(self) -> int:
        return len(self._items)


def test_audit_p2_1_slots_accepts_non_list_sequence_views() -> None:
    slot = _make_slot(0)
    clips = {slot.golfer_slug: _make_replay_clip(nq=52)}
    receipt = evaluate_roster_replay_readiness(
        _SlotSequence((slot,)), clips, require_full_roster=False
    )
    assert receipt.ready is True


def test_audit_p2_1_roster_validates_each_slot_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.shared.python.workspace.necromatcher_roster_replay_readiness as mod

    calls: list[str] = []
    real_validate = mod._validate_slot

    def _spy(slot: GolferPeriodSlotV1) -> None:
        calls.append(slot.golfer_slug)
        real_validate(slot)

    monkeypatch.setattr(mod, "_validate_slot", _spy)
    slot = _make_slot(0)
    evaluate_roster_replay_readiness(
        [slot], {slot.golfer_slug: _make_replay_clip(nq=52)}, require_full_roster=False
    )
    assert calls == [slot.golfer_slug]


def test_audit_p0_1_masked_array_cannot_seal_missing_grip_entries() -> None:
    slot = _make_slot(0)
    base = _make_replay_clip(nq=slot.expected_nq)
    masked_grip: np.ma.MaskedArray = np.ma.masked_array(
        np.full(30, 0.004), mask=[True] + [False] * 29
    )
    clip = dataclasses.replace(base, lead_grip_error_m=masked_grip)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_audit_p0_2_refuses_time_origin_below_bounded_epoch() -> None:
    slot = _make_slot(0)
    base = _make_replay_clip(nq=slot.expected_nq)
    shifted = dataclasses.replace(
        base, times_s=np.asarray(base.times_s, dtype=float) - 2.0e6
    )
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, shifted)


def test_audit_p0_2_refuses_time_origin_above_bounded_epoch() -> None:
    slot = _make_slot(0)
    base = _make_replay_clip(nq=slot.expected_nq)
    shifted = dataclasses.replace(
        base, times_s=np.asarray(base.times_s, dtype=float) + 2.0e6
    )
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, shifted)


def test_roster_refuses_mapping_whose_lookup_raises_raw_error() -> None:
    slot = _make_slot(0)

    class _ExplodingMap(dict):
        def __getitem__(self, key: object) -> object:
            raise RuntimeError("boom")

    clips = _ExplodingMap({slot.golfer_slug: _make_replay_clip(nq=slot.expected_nq)})
    with pytest.raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness([slot], clips, require_full_roster=False)


def test_trailing_newline_cannot_smuggle_slug_or_sha() -> None:
    slot = _make_slot(0)
    with pytest.raises(RosterReplayReadinessError, match="slug"):
        evaluate_golfer_replay_compatibility(
            _with(slot, golfer_slug=f"{slot.golfer_slug}\n"), _make_replay_clip(nq=52)
        )
    with pytest.raises(RosterReplayReadinessError, match="sha256"):
        evaluate_golfer_replay_compatibility(
            _with(slot, physics_sha256_before=f"{SHA_PHYS}\n"),
            _make_replay_clip(nq=52),
        )


def test_hostile_sequence_array_raises_contract_error_not_runtime() -> None:
    slot = _make_slot(0)

    class _ExplodingSequence(AbcSequence):
        def __getitem__(self, index: Any) -> Any:
            raise RuntimeError("boom")

        def __len__(self) -> int:
            return 30

    clip = _make_clip({"lead_grip_error_m": _ExplodingSequence()})
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_audit_p0_1_nested_bool_ndarray_in_list_cannot_bypass_bool_guard() -> None:
    slot = _make_slot(0)
    base = _make_replay_clip(nq=slot.expected_nq)
    times = [np.array(False), *np.asarray(base.times_s, dtype=float)[1:].tolist()]
    clip = _make_clip({"times_s": times})
    with pytest.raises(RosterReplayReadinessError, match="bool"):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_audit_p0_1_nested_masked_array_in_qpos_list_is_refused() -> None:
    slot = _make_slot(0)
    base = _make_replay_clip(nq=slot.expected_nq)
    rows: list[Any] = list(base.qpos)
    mask = np.zeros(base.qpos.shape[1], dtype=bool)
    mask[10] = True
    rows[0] = np.ma.array(base.qpos[0], mask=mask)
    clip = _make_clip({"qpos": rows})
    with pytest.raises(RosterReplayReadinessError, match="masked"):
        evaluate_golfer_replay_compatibility(slot, clip)


def test_audit_p0_2_refuses_unbounded_time_end() -> None:
    slot = _make_slot(0)
    base = _make_replay_clip(nq=slot.expected_nq)
    shifted = dataclasses.replace(base, times_s=np.linspace(0.0, 2.0e6, 30))
    with pytest.raises(RosterReplayReadinessError, match="times_s"):
        evaluate_golfer_replay_compatibility(slot, shifted)


class _EvilHashStr(str):
    def __hash__(self) -> int:
        raise RuntimeError("hash boom")


class _EvilStripStr(str):
    def strip(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("strip boom")


class _EvilEqStr(str):
    def __eq__(self, other: object) -> bool:
        raise RuntimeError("eq boom")

    def __hash__(self) -> int:
        return str.__hash__(self)


def test_hostile_str_subclass_fields_raise_contract_error_not_raw() -> None:
    slot, clip, raises = _make_slot(0), _make_replay_clip(nq=52), pytest.raises
    rep, ev = dataclasses.replace, evaluate_golfer_replay_compatibility
    with raises(RosterReplayReadinessError):
        ev(rep(slot, wave_id=_EvilHashStr("wave_a")), clip)
    with raises(RosterReplayReadinessError):
        ev(rep(slot, handedness=_EvilHashStr("right_handed")), clip)
    with raises(RosterReplayReadinessError):
        ev(
            rep(slot, manifest_rel_path=_EvilStripStr(slot.manifest_rel_path)),
            clip,
        )
    with raises(RosterReplayReadinessError):
        ev(rep(_make_slot(18), uncertainty_note=_EvilStripStr("a note")), clip)
    with raises(RosterReplayReadinessError):
        ev(rep(slot, handedness=_EvilEqStr("right_handed")), clip)
    with raises(RosterReplayReadinessError):
        ev(slot, rep(clip, frame_id=_EvilEqStr("z_up_rh")))
    with raises(RosterReplayReadinessError):
        evaluate_roster_replay_readiness(
            [rep(slot, golfer_slug=_EvilHashStr(slot.golfer_slug))],
            {slot.golfer_slug: clip},
            require_full_roster=False,
        )


def _reslotted(
    slots: tuple[GolferPeriodSlotV1, ...], split: list[str]
) -> tuple[GolferPeriodSlotV1, ...]:
    return tuple(
        dataclasses.replace(s, wave_id=w) for s, w in zip(slots, split, strict=True)
    )


def test_ac01_wave_split_is_a_property_of_the_roster_not_the_flag() -> None:
    """A 19-slot roster must satisfy the #16432 7/8/4 split even when not required.

    ``require_full_roster=False`` exists for single-slot probes; it must not be a
    switch that hides an actual 19-golfer roster carrying a wrong split, which is
    the fail-open reported in review 6396877779 blocker 3.
    """
    base = tuple(_make_slot(i) for i in range(19))
    clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in base}
    for split in (
        ["wave_a"] * 19,
        ["wave_a"] * 6 + ["wave_b"] * 8 + ["wave_c"] * 5,
        ["wave_a"] * 7 + ["wave_b"] * 8 + ["wave_c"] * 3 + ["wave_a"],
    ):
        with pytest.raises(RosterReplayReadinessError, match="wave split"):
            evaluate_roster_replay_readiness(
                _reslotted(base, split), clips, require_full_roster=False
            )
    honest = _reslotted(base, ["wave_a"] * 7 + ["wave_b"] * 8 + ["wave_c"] * 4)
    receipt = evaluate_roster_replay_readiness(honest, clips, require_full_roster=False)
    assert receipt.ready is True and receipt.golfer_count == 19
    assert receipt.wave_counts == {"wave_a": 7, "wave_b": 8, "wave_c": 4}


def _roster_of(count: int, wave: str) -> tuple[GolferPeriodSlotV1, ...]:
    """Return ``count`` distinct slots all assigned to ``wave``."""
    return tuple(
        dataclasses.replace(
            _make_slot(i % 19), golfer_slug=f"golfer-{i:02d}-extra", wave_id=wave
        )
        for i in range(count)
    )


def test_ac01_over_full_roster_is_refused_even_in_probe_mode() -> None:
    """A roster larger than 19 is never a NecroMatcher roster, so no flag may hide it.

    ``require_full_roster=False`` exists for *partial* rosters; keying the
    roster-size invariant on it let a 20- or 25-golfer roster carrying a
    nonsense wave split be sealed ``ready`` — the same fail-open shape as
    review 6396877779 blocker 3, one step over the full size.
    """
    for count, wave in ((20, "wave_a"), (25, "wave_c")):
        slots = _roster_of(count, wave)
        clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in slots}
        with pytest.raises(RosterReplayReadinessError, match="19"):
            evaluate_roster_replay_readiness(slots, clips, require_full_roster=False)
    partial = _roster_of(18, "wave_a")
    partial_clips = {
        s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in partial
    }
    receipt = evaluate_roster_replay_readiness(
        partial, partial_clips, require_full_roster=False
    )
    assert receipt.ready is True and receipt.golfer_count == 18


def test_ac01_partial_roster_probe_still_skips_the_wave_split() -> None:
    slot = _make_slot(0)
    clip = _make_replay_clip(nq=slot.expected_nq)
    receipt = evaluate_roster_replay_readiness(
        [slot], {slot.golfer_slug: clip}, require_full_roster=False
    )
    assert receipt.ready is True and receipt.golfer_count == 1
    assert receipt.wave_counts == {"wave_a": 1}


def test_receipt_sha256_binds_slot_provenance_not_only_verdicts() -> None:
    """Forged-record guard: a receipt transplanted across provenance must not verify.

    The receipt hash must be recomputed from the evaluated inputs, so two
    rosters that differ only in physics SHA-256 or manifest path (both
    legitimate, distinct records) cannot share one ``receipt_sha256``.
    """
    base = tuple(_make_slot(i) for i in range(19))
    clips = {s.golfer_slug: _make_replay_clip(nq=s.expected_nq) for s in base}
    honest = evaluate_roster_replay_readiness(base, clips, generated_at=_EVAL_AT)
    other_physics = tuple(
        dataclasses.replace(
            s, physics_sha256_before="c3" * 32, physics_sha256_after="c3" * 32
        )
        for s in base
    )
    assert (
        evaluate_roster_replay_readiness(
            other_physics, clips, generated_at=_EVAL_AT
        ).receipt_sha256
        != honest.receipt_sha256
    )
    other_manifest = tuple(
        dataclasses.replace(s, manifest_rel_path="manifests/other/MANIFEST.json")
        for s in base
    )
    assert (
        evaluate_roster_replay_readiness(
            other_manifest, clips, generated_at=_EVAL_AT
        ).receipt_sha256
        != honest.receipt_sha256
    )
    # Determinism is preserved: identical inputs at one instant recompute the
    # same receipt.
    assert (
        evaluate_roster_replay_readiness(
            base, clips, generated_at=_EVAL_AT
        ).receipt_sha256
        == honest.receipt_sha256
    )


@pytest.mark.parametrize(
    ("field", "slot_kwargs", "clip_kwargs"),
    [
        ("golfer_slug", {"golfer_slug": "golfer-99-period"}, {}),
        ("wave_id", {"wave_id": "wave_c"}, {}),
        ("era_decade", {"era_decade": 1990}, {}),
        (
            "handedness",
            {"handedness": "left_handed"},
            {"handedness": "left_handed"},
        ),
        ("stature_m", {"stature_m": 1.95}, {}),
        ("total_mass_kg", {"total_mass_kg": 101.5}, {}),
        ("expected_nq", {"expected_nq": 44}, {}),
        (
            "mass_provenance",
            {
                "mass_provenance": "unmeasured_historical_estimate",
                "anatomy_qualified": False,
                "uncertainty_note": "historical estimate",
            },
            {},
        ),
        ("anatomy_qualified", {"anatomy_qualified": False}, {}),
        ("provenance_badge", {"provenance_badge": "observed"}, {}),
        ("uncertainty_note", {"uncertainty_note": "revised note"}, {}),
        ("appearance_manifest_sha256", {"appearance_manifest_sha256": "d4" * 32}, {}),
        (
            "physics_sha256_before",
            {"physics_sha256_before": "e5" * 32, "physics_sha256_after": "e5" * 32},
            {},
        ),
        (
            "manifest_rel_path",
            {"manifest_rel_path": "manifests/necromatcher/alt/MANIFEST.json"},
            {},
        ),
    ],
)
def test_receipt_sha256_binds_every_validated_slot_field(
    field: str, slot_kwargs: dict[str, Any], clip_kwargs: dict[str, Any]
) -> None:
    """Forged-record guard: no validated slot field may escape the receipt hash.

    A hand-picked provenance tuple left ``stature_m``, ``total_mass_kg`` and
    ``uncertainty_note`` unbound, so a 1.78 m / 77.6 kg roster and a
    2.10 m / 120 kg roster could present one ``receipt_sha256``.
    """
    base_slot = _make_slot(0)
    base_clip = _make_replay_clip(nq=base_slot.expected_nq)
    honest = evaluate_roster_replay_readiness(
        [base_slot],
        {base_slot.golfer_slug: base_clip},
        require_full_roster=False,
        generated_at=_EVAL_AT,
    )
    slot = dataclasses.replace(base_slot, **slot_kwargs)
    clip = dataclasses.replace(_make_replay_clip(nq=slot.expected_nq), **clip_kwargs)
    mutated = evaluate_roster_replay_readiness(
        [slot],
        {slot.golfer_slug: clip},
        require_full_roster=False,
        generated_at=_EVAL_AT,
    )
    assert mutated.ready is True
    assert mutated.receipt_sha256 != honest.receipt_sha256, (
        f"{field} is validated but not bound into receipt_sha256"
    )


@pytest.mark.parametrize(
    "bad_clip_id", ["", "   ", "  padded  ", "x\n", "x\x00y", "x\ty", "x\x7fy"]
)
def test_clip_id_must_be_a_plain_nonempty_token(bad_clip_id: str) -> None:
    slot = _make_slot(0)
    clip = dataclasses.replace(_make_replay_clip(), clip_id=bad_clip_id)
    with pytest.raises(RosterReplayReadinessError):
        evaluate_golfer_replay_compatibility(slot, clip)


# --- exact-head review 6466302887 (2026-12-22), blocking findings B1-B4 ---


def _receipt(
    clip: KinematicReplayClipV1, slot: GolferPeriodSlotV1 | None = None
) -> str:
    """Return the roster receipt hash for one slot/clip pair (probe mode)."""
    slot = _make_slot(0) if slot is None else slot
    return evaluate_roster_replay_readiness(
        [slot],
        {slot.golfer_slug: clip},
        require_full_roster=False,
        generated_at=_EVAL_AT,
    ).receipt_sha256


def test_b1_historical_era_decades_are_representable() -> None:
    """#16432 lists Bobby Jones with 1920s-1930s attire, so 1920/1930/1940 are real eras."""
    for era in (1920, 1930, 1940):
        slot = dataclasses.replace(_make_slot(0), era_decade=era)
        verdict = evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))
        assert verdict.compatible is True
    with pytest.raises(RosterReplayReadinessError, match="era"):
        evaluate_golfer_replay_compatibility(
            dataclasses.replace(_make_slot(0), era_decade=1945),
            _make_replay_clip(nq=52),
        )


def test_b2_receipt_binds_every_validated_clip_field() -> None:
    """A receipt transplanted onto a different replay must not match.

    The receipt hashed only (slug, wave, clip_id, compatible) and the three
    maxima, so clips differing in ``qpos``/``times_s``/grip arrays, joint
    limits, phase indices or a mirror-verified handedness shared one receipt.
    """
    base = _make_replay_clip(nq=52)
    honest = _receipt(base)
    qpos = base.qpos.copy()
    qpos[5, 10] = 0.1
    times = base.times_s.copy()
    times[5] += 0.001
    lead = base.lead_grip_error_m.copy()
    lead[0] = 0.0045
    trail = base.trail_grip_error_m.copy()
    trail[0] = 0.0045
    gap = base.inter_hand_gap_m.copy()
    gap[0] = 0.10
    variants = {
        "qpos": _make_clip({"qpos": qpos}),
        "times_s": _make_clip({"times_s": times}),
        "lead_grip": _make_clip({"lead_grip_error_m": lead}),
        "trail_grip": _make_clip({"trail_grip_error_m": trail}),
        "inter_hand_gap": _make_clip({"inter_hand_gap_m": gap}),
        "joint_limits": _make_clip(
            {"jnt_min_rad": np.full(45, -1.4), "jnt_max_rad": np.full(45, 1.4)}
        ),
        "phase_indices": _make_clip({"phase_indices": (0, 8, 14, 20, 29)}),
        "mirrored_handedness": _make_clip(
            {"handedness": "left_handed", "mirrored_retarget_verified": True}
        ),
    }
    seen = {honest}
    for label, variant in variants.items():
        got = _receipt(variant)
        assert got not in seen, f"{label} is not bound into receipt_sha256"
        seen.add(got)


def test_b3_numpy_scalars_are_accepted_by_both_entry_points() -> None:
    """``_req_f64`` accepts np.float32/np.int64, so the receipt path must too."""
    slot = dataclasses.replace(
        _make_slot(0),
        stature_m=cast(Any, np.float32(1.75)),
        total_mass_kg=cast(Any, np.int64(77)),
    )
    clip = _make_replay_clip(nq=52)
    assert evaluate_golfer_replay_compatibility(slot, clip).compatible is True
    receipt = evaluate_roster_replay_readiness(
        [slot],
        {slot.golfer_slug: clip},
        require_full_roster=False,
        generated_at=_EVAL_AT,
    )
    plain = dataclasses.replace(_make_slot(0), stature_m=1.75, total_mass_kg=77)
    assert receipt.ready is True
    assert (
        receipt.receipt_sha256
        == evaluate_roster_replay_readiness(
            [plain],
            {plain.golfer_slug: clip},
            require_full_roster=False,
            generated_at=_EVAL_AT,
        ).receipt_sha256
    )


def test_b4_roster_refuses_duplicate_slug() -> None:
    first = _make_slot(0)
    dup = dataclasses.replace(_make_slot(1), golfer_slug=first.golfer_slug)
    clips = {first.golfer_slug: _make_replay_clip(nq=first.expected_nq)}
    with pytest.raises(RosterReplayReadinessError, match="duplicate"):
        evaluate_roster_replay_readiness([first, dup], clips, require_full_roster=False)


def test_b4_rejects_short_time_span() -> None:
    clip = _make_clip({"times_s": np.linspace(0.0, 1.0, 30)})
    with pytest.raises(ReplayCompatibilityError, match="times_s"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


def test_b4_rejects_pelvis_height_outside_band() -> None:
    qpos = _make_replay_clip(nq=52).qpos.copy()
    qpos[0, 2] = 0.40
    with pytest.raises(ReplayCompatibilityError, match="pelvis"):
        evaluate_golfer_replay_compatibility(_make_slot(0), _make_clip({"qpos": qpos}))


def test_b4_rejects_fewer_than_25_frames() -> None:
    base = _make_replay_clip(nq=52)
    n = 24
    clip = dataclasses.replace(
        base,
        times_s=np.linspace(0.0, 1.5, n),
        qpos=base.qpos[:n],
        lead_grip_error_m=base.lead_grip_error_m[:n],
        trail_grip_error_m=base.trail_grip_error_m[:n],
        inter_hand_gap_m=base.inter_hand_gap_m[:n],
        phase_indices=(0, 6, 12, 18, 23),
    )
    with pytest.raises(ReplayCompatibilityError, match="trajectory length"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


def test_b4_rejects_inter_hand_gap_outside_band() -> None:
    gap = _make_replay_clip(nq=52).inter_hand_gap_m.copy()
    gap[5] = 0.02
    with pytest.raises(ReplayCompatibilityError, match="inter_hand_gap"):
        evaluate_golfer_replay_compatibility(
            _make_slot(0), _make_clip({"inter_hand_gap_m": gap})
        )


def test_b4_rejects_joint_position_beyond_limits() -> None:
    qpos = _make_replay_clip(nq=52).qpos.copy()
    qpos[3, 8] = 2.0
    with pytest.raises(ReplayCompatibilityError, match="joint limit"):
        evaluate_golfer_replay_compatibility(_make_slot(0), _make_clip({"qpos": qpos}))


def test_b4_rejects_lead_grip_over_limit() -> None:
    lead = _make_replay_clip(nq=52).lead_grip_error_m.copy()
    lead[3] = 0.02
    with pytest.raises(ReplayCompatibilityError, match="lead_grip"):
        evaluate_golfer_replay_compatibility(
            _make_slot(0), _make_clip({"lead_grip_error_m": lead})
        )


def test_negative_trail_grip_sample_is_refused() -> None:
    clip = _make_replay_clip()
    clip.trail_grip_error_m[19] = -0.001
    with pytest.raises(ReplayCompatibilityError, match="trail_grip$"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


@pytest.mark.parametrize("indices", [(False, 8, 14, 19, 29), (0, 8, 14, 19.0, 29)])
def test_phase_indices_require_plain_integers(indices: tuple[object, ...]) -> None:
    # Both sequences are ordered. The fourth index is never used for slicing.
    clip = _make_clip({"phase_indices": indices})
    with pytest.raises(ReplayCompatibilityError, match="phase_indices$"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


@pytest.mark.parametrize("frame", [0, 14, 29], ids=["d0", "d1", "d2"])
def test_phase_norm_overflow_is_refused(frame: int) -> None:
    clip = _make_replay_clip()
    # Only the squared distance overflows. The sample and limit span are finite.
    clip.jnt_max_rad[0] = 2e200
    clip.qpos[frame, 7] = 1e200
    with pytest.raises(ReplayCompatibilityError, match="phase collapse$"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


@pytest.mark.parametrize("motion", ["translation", "rotation"])
def test_root_motion_cannot_mask_a_collapsed_joint_phase(motion: str) -> None:
    clip = _make_replay_clip()
    clip.qpos[8, 7:] = clip.qpos[0, 7:]
    if motion == "translation":
        clip.qpos[8, 0] = 0.5
    else:
        clip.qpos[8, 3:7] = [0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ReplayCompatibilityError, match="phase collapse$"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


@pytest.mark.parametrize(
    "rows",
    [
        (0.0, 0.3, 0.7),
        (0.5, 0.7, 1.2),
        (0.5, 0.8, 1.0),
    ],
    ids=["d0-collapse", "d1-collapse", "d2-collapse"],
)
def test_b4_phase_collapse_thresholds_are_each_load_bearing(
    rows: tuple[float, float, float],
) -> None:
    qpos = _make_replay_clip(nq=52).qpos.copy()
    for frame, value in zip((8, 14, 29), rows, strict=True):
        qpos[frame, 7:11] = 0.0
        qpos[frame, 7] = value
    with pytest.raises(ReplayCompatibilityError, match="phase collapse"):
        evaluate_golfer_replay_compatibility(_make_slot(0), _make_clip({"qpos": qpos}))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_b4_non_finite_slot_scalars_match_the_finite_message(bad: float) -> None:
    slot = _with(_make_slot(0), stature_m=bad)
    with pytest.raises(RosterReplayReadinessError, match="must be finite"):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


def test_b4_inertia_authority_is_enforced() -> None:
    slot = _with(_make_slot(0), inertia_authority="de_leva_1996_table5")
    with pytest.raises(RosterHonestyContractError, match="inertia_authority"):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip(nq=52))


def test_b4_receipt_refuses_non_mapping_wave_counts() -> None:
    bad: Any = None
    with pytest.raises(RosterReplayReadinessError):
        RosterReplayReadinessReceiptV1(
            schema_version="v/1",
            ready=True,
            golfer_count=0,
            wave_counts=bad,
            verdicts=(),
            roster=(),
            generated_at=_EVAL_AT,
            roster_digest="0" * 64,
            receipt_sha256="0" * 64,
        )


def test_evaluated_receipt_is_sealed_and_verifies_with_freshness() -> None:
    """The evaluator's receipt must pass the sealed recomputed verifier."""
    from src.shared.python.workspace.necromatcher_roster_replay_readiness import (
        verify_readiness_receipt,
    )

    slot = _make_slot(0)
    clip = _make_replay_clip(nq=slot.expected_nq)
    receipt = evaluate_roster_replay_readiness(
        [slot],
        {slot.golfer_slug: clip},
        require_full_roster=False,
        generated_at=_EVAL_AT,
    )
    assert len(receipt.evaluation_digest) == 64
    verify_readiness_receipt(receipt, now=_EVAL_AT, max_age_s=3600)
    with pytest.raises(RosterReplayReadinessError, match="stale|generated_at"):
        verify_readiness_receipt(receipt, now="2026-12-23T02:00:00Z", max_age_s=3600)


def test_b4_receipt_normalizes_negative_zero_in_arrays() -> None:
    base = _make_replay_clip(nq=52)
    neg = base.times_s.copy()
    neg[0] = -0.0
    assert np.signbit(neg[0])
    assert _receipt(dataclasses.replace(base, times_s=neg)) == _receipt(base)


def test_b4_req_f64_normalizes_negative_zero() -> None:
    import src.shared.python.workspace.necromatcher_roster_replay_readiness as mod

    assert math.copysign(1.0, mod._req_f64(-0.0, "x", -1.0, 1.0)) == 1.0


@pytest.mark.parametrize(
    ("index", "value", "guard"),
    [
        ((0, 2), 1.36, "pelvis Z"),
        ((5, 20), -1.51, "joint limit"),
    ],
)
def test_b4_rejects_the_opposite_qpos_bound(
    index: tuple[int, int], value: float, guard: str
) -> None:
    clip = _make_replay_clip()
    clip.qpos[index] = value
    with pytest.raises(ReplayCompatibilityError, match=guard):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)


def test_b4_rejects_inter_hand_gap_above_band() -> None:
    clip = _make_replay_clip()
    clip.inter_hand_gap_m[5] = 0.161
    with pytest.raises(ReplayCompatibilityError, match="inter_hand_gap"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)
