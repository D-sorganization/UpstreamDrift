"""Tests for the settings-driven address posture refit projector (#15277)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.motion_matching.address_posture_refit_15277 import (
    AddressRefitConstraintError,
    AddressRefitSettings,
    AddressRefitSettingsError,
    AddressRefitState,
    FootPose,
    RigSettings,
    SegmentSettings,
    SolverSettings,
    parse_address_refit_settings,
    project_address_posture_refit,
)

pytestmark = pytest.mark.unit

_DEG = math.pi / 180.0


def _segment(target: float, band: tuple[float, float], sign: float) -> dict[str, float]:
    keys = ("target_rad", "neutral_min_rad", "neutral_max_rad", "rom_min_rad")
    values = (target, *band, -30.0)
    out = {k: v * _DEG for k, v in zip(keys, values, strict=True)}
    return {**out, "rom_max_rad": 45.0 * _DEG, "weight": 20.0, "flexion_sign": sign}


def _payload() -> dict[str, Any]:
    return {
        "frame_id": "z_up_rh",
        "units": "SI",
        "segments": {
            "lumbar": _segment(2.0, (-3.0, 7.0), 1.0),
            "thoracic": _segment(10.0, (5.0, 15.0), -1.0),
        },
        "solver": {
            "damping": 1.0,
            "step_cap_rad": 0.05,
            "tol_rad": 1e-4,
            "max_iterations": 200,
            "arm_damping": 1e-10,
        },
        "rig": {
            "hand_closure_max_err_m": 1e-4,
            "foot_pos_max_drift_m": 1e-3,
            "foot_rot_max_drift_rad": 1e-2,
            "so3_tol": 1e-9,
        },
    }


def _yaw(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _feet() -> dict[str, FootPose]:
    return {
        "lead": FootPose(np.array([0.2, 0.15, 0.0]), _yaw(0.3)),
        "trail": FootPose(np.array([0.2, -0.15, 0.0]), _yaw(-0.1)),
    }


def _state(n_arm: int = 8) -> AddressRefitState:
    rng = np.random.default_rng(3)
    return AddressRefitState(
        spine_q=np.array([0.30, -0.05]),  # lumbar rounded, thoracic flat
        arm_q=np.zeros(n_arm),
        hand_error_m=np.full(6, 2e-5),
        spine_jacobian=rng.normal(scale=0.4, size=(6, 2)),
        arm_jacobian=rng.normal(scale=0.5, size=(6, n_arm)),
        feet=_feet(),
        feet_reference=_feet(),
    )


_MISSING = object()


def _edited(edits: dict[tuple[str, ...], Any]) -> dict[str, Any]:
    payload = _payload()
    for path, value in edits.items():
        node = payload
        for key in path[:-1]:
            node = node[key]
        if value is _MISSING:
            del node[path[-1]]
        else:
            node[path[-1]] = value
    return payload


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("frame_id",), "y_up"),
        (("units",), "mm"),
        (("segments", "lumbar", "rom_min_rad"), 0.0),  # rom_min >= neutral_min
        (("segments", "lumbar", "target_rad"), 0.5),  # target outside band
        (("segments", "thoracic", "neutral_max_rad"), 1.0),  # beyond rom_max
        (("segments", "lumbar", "weight"), -1.0),
        (("segments", "lumbar", "flexion_sign"), 0.5),
        (("segments", "lumbar", "target_rad"), float("nan")),
        (("solver", "damping"), 0.0),
        (("solver", "step_cap_rad"), -0.1),
        (("solver", "max_iterations"), 0),
        (("rig", "hand_closure_max_err_m"), 0.0),
        (("rig", "foot_rot_max_drift_rad"), -1.0),
        (("segments", "thoracic"), _MISSING),
        (("solver", "tol_rad"), _MISSING),
        (("rig",), _MISSING),
    ],
)
def test_ac1_parse_fails_closed(path: tuple[str, ...], value: Any) -> None:
    with pytest.raises(AddressRefitSettingsError):
        parse_address_refit_settings(_edited({path: value}))


def _refit(state: AddressRefitState | None = None, **edits: Any) -> Any:
    settings = parse_address_refit_settings(_edited(edits.get("settings", {})))
    return project_address_posture_refit(state or _state(), settings)


def test_ac2_refit_converges_into_bands_at_target() -> None:
    result = _refit()
    assert result.spine_q[0] == pytest.approx(2.0 * _DEG, abs=1e-4)
    # thoracic is flexion-negative in the model: forward bend is -10 deg
    assert result.spine_q[1] == pytest.approx(-10.0 * _DEG, abs=1e-4)
    assert result.in_band == {"lumbar": True, "thoracic": True}
    assert result.iterations > 1  # the step cap forces several damped steps


def test_ac2_zero_weight_leaves_segment_unchanged() -> None:
    result = _refit(settings={("segments", "lumbar", "weight"): 0.0})
    assert result.spine_delta[0] == 0.0
    assert result.spine_q[0] == 0.30
    assert result.in_band == {"lumbar": False, "thoracic": True}


def test_ac1_ac2_settings_change_moves_target() -> None:
    result = _refit(settings={("segments", "lumbar", "target_rad"): 5.0 * _DEG})
    assert result.spine_q[0] == pytest.approx(5.0 * _DEG, abs=1e-4)


def test_ac2_step_cap_prevents_convergence_in_one_step() -> None:
    with pytest.raises(AddressRefitConstraintError):
        _refit(settings={("solver", "max_iterations"): 1})


def test_ac3_arms_close_both_hands_on_grip() -> None:
    state = _state()
    result = _refit(state)
    predicted = (
        state.hand_error_m
        + state.spine_jacobian @ result.spine_delta
        + state.arm_jacobian @ (result.arm_q - state.arm_q)
    )
    after = result.hand_error_after_m
    norms = (np.linalg.norm(predicted[:3]), np.linalg.norm(predicted[3:]))
    assert norms == pytest.approx((after["lead"], after["trail"]))
    assert max(after.values()) <= 1e-4


def test_ac4_feet_are_returned_unmutated() -> None:
    state = _state()
    before = {s: (f.position_m.copy(), f.rotation.copy()) for s, f in _feet().items()}
    result = _refit(state)
    for side, (position, rotation) in before.items():
        assert np.array_equal(result.feet[side].position_m, position)
        assert np.array_equal(result.feet[side].rotation, rotation)
        assert np.array_equal(state.feet[side].position_m, position)


def _foot(side: str, offset: float = 0.0, yaw: float = 0.0) -> dict[str, FootPose]:
    feet = _feet()
    feet[side] = FootPose(
        feet[side].position_m + offset, feet[side].rotation @ _yaw(yaw)
    )
    return feet


_MIRROR = {"lead": FootPose(np.array([0.2, 0.15, 0.0]), np.diag([1.0, 1.0, -1.0]))}


@pytest.mark.parametrize(
    "edits",
    [
        {"spine_q": np.array([2.0, 0.0])},  # outside the lumbar ROM
        {"arm_q": np.zeros(2), "arm_jacobian": np.eye(6)[:, :2]},  # grip open
        {"feet": _foot("lead", offset=0.01)},  # lead foot slid
        {"feet": _foot("trail", yaw=0.05)},  # trail foot turned
        {"feet": {**_feet(), **_MIRROR}, "feet_reference": {**_feet(), **_MIRROR}},
        {"feet": {"lead": _feet()["lead"]}},  # trail foot missing
        {"spine_jacobian": np.zeros((6, 3))},  # shape mismatch: typed error
    ],
)
def test_ac4_unmet_constraint_fails_closed(edits: dict[str, Any]) -> None:
    with pytest.raises(AddressRefitConstraintError):
        _refit(replace(_state(), **edits))


def _poisoned(side: str, field: str, bad: float) -> FootPose:
    foot = _feet()[side]
    position, rotation = foot.position_m.copy(), foot.rotation.copy()
    (position if field == "position_m" else rotation).flat[0] = bad
    return FootPose(position, rotation)


@pytest.mark.parametrize("target", ["feet", "feet_reference", "both"])
@pytest.mark.parametrize("field", ["position_m", "rotation"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_ac4_non_finite_foot_fails_closed(target: str, field: str, bad: float) -> None:
    poisoned = {**_feet(), "lead": _poisoned("lead", field, bad)}
    state = _state()
    if target in ("feet", "both"):
        state = replace(state, feet=poisoned)
    if target in ("feet_reference", "both"):
        state = replace(state, feet_reference=poisoned)
    with pytest.raises(AddressRefitConstraintError, match="finite"):
        _refit(state)


@pytest.mark.parametrize(
    "bad_vec",
    [
        np.array([True, False], dtype=bool),
        np.array([np.nan, 0.1]),
        np.array([np.inf, 0.1]),
        np.array([0.0, "bad"], dtype=object),
        np.array([0.0 + 1.0j, 0.1]),
    ],
)
def test_audit_p0_1_rejects_bool_nonfinite_object_complex_pre_coercion(
    bad_vec: np.ndarray,
) -> None:
    with pytest.raises(AddressRefitConstraintError):
        _refit(replace(_state(), spine_q=bad_vec))


def test_audit_p0_1_rejects_bool_foot_pose() -> None:
    bool_foot = FootPose(np.array([True, False, False]), np.eye(3, dtype=bool))
    feet = {"lead": bool_foot, "trail": bool_foot}
    with pytest.raises(AddressRefitConstraintError):
        _refit(replace(_state(), feet=feet, feet_reference=feet))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("spine_q", [0.30, False]),
        ("spine_q", [0.30, np.bool_(True)]),
        ("arm_q", [False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ("hand_error_m", [0.0, False, 0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_audit_p0_1_rejects_mixed_bool_sequences_pre_coercion(
    field: str, bad: list
) -> None:
    with pytest.raises(AddressRefitConstraintError, match="bool"):
        _refit(replace(_state(), **cast(dict[str, Any], {field: bad})))


def test_audit_p0_1_rejects_mixed_bool_nested_sequence() -> None:
    rotation = [[False, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    foot = FootPose(cast(Any, [0.2, 0.15, 0.0]), cast(Any, rotation))
    feet = {"lead": foot, "trail": foot}
    with pytest.raises(AddressRefitConstraintError, match="bool"):
        _refit(replace(_state(), feet=feet, feet_reference=feet))


def test_audit_p0_2_driven_segment_outside_band_at_tol_fails_closed() -> None:
    # Lumbar target (2 deg) is in band, tol is wide, and the input spine is
    # within tol of the target yet outside the neutral band (-3..7 deg):
    # flex-space input 7.5 deg vs target 2 deg, |diff| = 5.5 deg <= tol 6 deg.
    edits = {
        ("segments", "lumbar", "neutral_max_rad"): 7.0 * _DEG,
        ("solver", "tol_rad"): 6.0 * _DEG,
        ("segments", "thoracic", "weight"): 0.0,
    }
    state = replace(_state(), spine_q=np.array([7.5 * _DEG, -0.05]))
    with pytest.raises(AddressRefitConstraintError, match="neutral band"):
        _refit(state, settings=edits)


def test_audit_p1_1_rejects_multi_revolution_arm_compensation() -> None:
    state = replace(
        _state(),
        spine_q=np.array([0.25, -0.05]),
        spine_jacobian=np.array([[-0.2, 0.0], *[[0.0, 0.0]] * 5]),
        arm_jacobian=1e-3 * np.eye(6),
    )
    with pytest.raises(AddressRefitConstraintError, match="arm"):
        _refit(state, settings={("solver", "arm_damping"): 1e-9})


@pytest.mark.parametrize("so3_tol", [6.0, 1e-3])
def test_audit_p1_2_rejects_widened_so3_tol(so3_tol: float) -> None:
    with pytest.raises(AddressRefitSettingsError):
        parse_address_refit_settings(_edited({("rig", "so3_tol"): so3_tol}))
    with pytest.raises(AddressRefitSettingsError):
        RigSettings(1e-4, 1e-3, 1e-2, so3_tol)


@pytest.mark.parametrize("bad_iters", [10.0, True, 0, -3, "50", float("inf")])
def test_audit_p1_3_rejects_non_int_or_out_of_range_max_iterations(
    bad_iters: Any,
) -> None:
    with pytest.raises(AddressRefitSettingsError):
        parse_address_refit_settings(_edited({("solver", "max_iterations"): bad_iters}))


def test_audit_p1_3_rejects_negative_damping_direct_dto() -> None:
    with pytest.raises(AddressRefitSettingsError):
        SolverSettings(
            damping=-1.0,
            step_cap_rad=0.1,
            tol_rad=1e-3,
            max_iterations=5,
            arm_damping=1e-6,
        )
    with pytest.raises(AddressRefitSettingsError):
        SolverSettings(1.0, 0.1, 1e-3, 5, -1.0)  # type: ignore[arg-type]


def test_audit_p2_1_outputs_are_read_only() -> None:
    result = _refit()
    for arr in (result.spine_q, result.spine_delta, result.arm_q):
        assert not arr.flags.writeable
    for foot in result.feet.values():
        assert not foot.position_m.flags.writeable
        assert not foot.rotation.flags.writeable


def test_audit_p1_3_p2_1_zero_arm_dof_rejected() -> None:
    state = replace(_state(), arm_q=np.zeros(0), arm_jacobian=np.zeros((6, 0)))
    with pytest.raises(AddressRefitConstraintError):
        _refit(state)


def test_audit_p2_1_none_feet_raises_typed_error() -> None:
    with pytest.raises(AddressRefitConstraintError):
        _refit(replace(_state(), feet=None))  # type: ignore[arg-type]


def test_audit_scalar_bool_rejected_in_settings() -> None:
    with pytest.raises(AddressRefitSettingsError):
        parse_address_refit_settings(
            _edited({("segments", "lumbar", "weight"): np.bool_(True)})
        )
    settings: AddressRefitSettings = parse_address_refit_settings(_payload())
    assert settings.solver.max_iterations == 200


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
@pytest.mark.parametrize(
    "path",
    [
        ("segments", "lumbar", "target_rad"),
        ("segments", "thoracic", "weight"),
        ("solver", "damping"),
        ("rig", "so3_tol"),
    ],
)
def test_audit_scalar_huge_int_rejected_typed(path: tuple[str, ...], huge: int) -> None:
    with pytest.raises(AddressRefitSettingsError):
        parse_address_refit_settings(_edited({path: huge}))
    with pytest.raises(AddressRefitSettingsError):
        SegmentSettings(huge, -0.1, 0.1, -0.5, 0.8, 1.0, 1.0)
