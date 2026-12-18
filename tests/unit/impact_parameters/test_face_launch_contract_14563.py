"""Clubhead face-frame SO(3) and launch-state contract tests (#14563, SHOW-C7)."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from typing import Any

import numpy as np
import pytest

from src.shared.python.impact_parameters.face_launch_contract import (
    LAUNCH_STATE_SCHEMA_VERSION,
    BallLaunchInputV1,
    FaceLaunchContractError,
    build_validated_launch_state,
    validate_clubhead_face_frame,
    verify_cross_engine_face_launch_parity,
)
from src.shared.python.physics.flight_trajectory_export import (
    export_validated_launch_state,
)

pytestmark = pytest.mark.unit

_X = np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _nominal_rotation_and_normal() -> tuple[np.ndarray, np.ndarray]:
    """12 deg dynamic loft (+Z up) and -2 deg face angle."""
    r_mat = _rot_z(math.radians(-2.0)) @ _rot_y(-math.radians(12.0))
    return r_mat, r_mat @ _X


_BALL_FIELDS = {f.name for f in dataclasses.fields(BallLaunchInputV1)}


def _state(engine: str, r_mat: np.ndarray, vel: np.ndarray, **kw: object) -> object:
    ball: dict[str, object] = {
        "ball_pos_m": np.array([0.0, 0.0, 0.06], dtype=np.float64),
        "ball_vel_mps": vel,
        "ball_spin_rad_s": np.array([0.0, 255.0, -20.0], dtype=np.float64),
        "clubhead_speed_mps": 55.88,
        "cor": 0.83,
    }
    frame: dict[str, object] = {
        "r_club_to_world": r_mat,
        "face_normal_world": r_mat @ _X,
    }
    engine_id = str(kw.pop("engine_id", engine))
    for key, value in kw.items():
        (ball if key in _BALL_FIELDS else frame)[key] = value
    return build_validated_launch_state(
        engine_id, ball=BallLaunchInputV1(**ball), **frame
    )


@pytest.mark.parametrize("ball", [None, {"ball_pos_m": (0.0, 0.0, 0.06)}, (1, 2, 3)])
def test_launch_state_requires_a_ball_launch_input(ball: Any) -> None:
    r_mat, n_world = _nominal_rotation_and_normal()
    with pytest.raises(FaceLaunchContractError, match="BallLaunchInputV1"):
        build_validated_launch_state("mujoco", r_mat, n_world, ball)


def test_tv01_so3_and_unit_face_normal_accepts_valid_and_rejects_defects() -> None:
    r_mat, n_world = _nominal_rotation_and_normal()
    frame = validate_clubhead_face_frame(r_mat, n_world)
    assert frame.det_r == pytest.approx(1.0, abs=1e-12)
    assert frame.orthogonality_err_inf <= 1e-12
    assert frame.face_normal_norm == pytest.approx(1.0, abs=1e-12)

    r_reflect: np.ndarray = np.diag([1.0, 1.0, -1.0]).astype(np.float64)
    with pytest.raises(FaceLaunchContractError, match="det"):
        validate_clubhead_face_frame(r_reflect, _X)

    r_shear = r_mat.copy()
    r_shear[0, 1] += 1e-3
    with pytest.raises(FaceLaunchContractError, match="orthogonal"):
        validate_clubhead_face_frame(r_shear, n_world)

    with pytest.raises(FaceLaunchContractError, match="unit"):
        validate_clubhead_face_frame(r_mat, np.array([1.0, 0.0, 0.2]))

    with pytest.raises(FaceLaunchContractError, match="face_normal_local"):
        validate_clubhead_face_frame(r_mat, _X)

    with pytest.raises(FaceLaunchContractError, match="shape"):
        validate_clubhead_face_frame(np.eye(2), _X)


def test_tv02_launch_state_schema_export_and_forward_halfspace_guard() -> None:
    r_mat, _ = _nominal_rotation_and_normal()
    pos = np.array([0.0, -0.0, 0.065], dtype=np.float64)
    vel = np.array([75.0, -1.5, 16.0], dtype=np.float64)
    pos_orig, vel_orig = pos.copy(), vel.copy()

    state = _state("mujoco", r_mat, vel, ball_pos_m=pos)
    payload = export_validated_launch_state(state)  # type: ignore[arg-type]
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True)
    assert re.search(r"-0\.0(?![0-9])", encoded) is None
    assert math.copysign(1.0, payload["ball_pos_m"][1]) == 1.0  # type: ignore[index]
    assert payload["schema_version"] == LAUNCH_STATE_SCHEMA_VERSION
    assert payload["schema_version"] == "ud.impact_launch_state/1"
    assert payload["coordinate_frame"] == "z_up_rh"
    assert payload["units"] == "SI"
    assert payload["engine_id"] == "mujoco"
    assert payload["launch_speed_mps"] == pytest.approx(math.sqrt(5883.25), abs=1e-12)
    assert payload["launch_angle_rad"] == pytest.approx(
        math.atan2(16.0, math.hypot(75.0, -1.5)), abs=1e-12
    )
    assert np.array_equal(pos, pos_orig) and np.array_equal(vel, vel_orig)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.cor = 0.5  # type: ignore[attr-defined]

    with pytest.raises(FaceLaunchContractError, match="half-space"):
        _state("mujoco", r_mat, -vel)


def test_tv03_pre_coercion_bool_nan_inf_and_bounds_fail_closed() -> None:
    r_mat, _ = _nominal_rotation_and_normal()
    vel = np.array([70.0, 0.0, 14.0], dtype=np.float64)
    bad_inputs: list[dict[str, object]] = [
        {"clubhead_speed_mps": True},
        {"clubhead_speed_mps": np.bool_(True)},
        {"clubhead_speed_mps": 0.0},
        {"clubhead_speed_mps": math.inf},
        {"ball_pos_m": np.array([0.0, np.nan, 0.05])},
        {"ball_pos_m": np.array([True, False, True])},
        {"ball_pos_m": np.array([0.0, 0.0, -0.01])},
        {"ball_spin_rad_s": np.array([0.0, np.inf, 0.0])},
        {"cor": 1.05},
        {"cor": 0.0},
        {"engine_id": "bullet"},
    ]
    for override in bad_inputs:
        with pytest.raises(FaceLaunchContractError):
            _state("mujoco", r_mat, vel, **override)
    with pytest.raises(FaceLaunchContractError):
        _state("mujoco", r_mat, np.zeros(3))


def test_tv04_cross_engine_face_launch_parity_pass_and_reject() -> None:
    r_ref, _ = _nominal_rotation_and_normal()
    vel = np.array([74.0, -1.0, 15.5], dtype=np.float64)
    ref = _state("mujoco", r_ref, vel)

    r_ok = _rot_z(2e-7) @ r_ref
    verdict = verify_cross_engine_face_launch_parity(
        ref,  # type: ignore[arg-type]
        _state("drake", r_ok, vel + 1e-5),  # type: ignore[arg-type]
    )
    assert verdict.passed is True
    assert verdict.so3_geodesic_err_rad <= 1e-6

    r_bad = _rot_z(math.radians(0.5)) @ r_ref
    bad = verify_cross_engine_face_launch_parity(
        ref,  # type: ignore[arg-type]
        _state("pinocchio", r_bad, vel),  # type: ignore[arg-type]
    )
    assert bad.passed is False
    assert bad.so3_geodesic_err_rad == pytest.approx(math.radians(0.5), abs=1e-9)

    with pytest.raises(FaceLaunchContractError, match="distinct"):
        verify_cross_engine_face_launch_parity(ref, ref)  # type: ignore[arg-type]


def test_tv06_export_refuses_unvalidated_payload() -> None:
    with pytest.raises(TypeError, match="ValidatedLaunchStateV1"):
        export_validated_launch_state({"launch_speed_mps": 1.0})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "ball_vel",
    [
        [True, 0.0, 0.1],
        (40.0, np.bool_(False), 10.0),
        [np.float64(40.0), 0, True],
    ],
)
def test_mixed_sequence_with_a_bool_is_refused_before_coercion(ball_vel: Any) -> None:
    """Review 6383930401 item 1: np.asarray would promote the bool to 1.0."""
    r_mat, _ = _nominal_rotation_and_normal()
    with pytest.raises(FaceLaunchContractError, match="bool"):
        _state("mujoco", r_mat, ball_vel)


def test_nested_rotation_rows_with_a_bool_are_refused_before_coercion() -> None:
    r_mat, n_world = _nominal_rotation_and_normal()
    rows: list[list[Any]] = [list(map(float, row)) for row in r_mat]
    rows[2][2] = True
    with pytest.raises(FaceLaunchContractError, match="bool"):
        validate_clubhead_face_frame(rows, n_world)


def test_plain_numeric_sequences_are_still_accepted() -> None:
    r_mat, n_world = _nominal_rotation_and_normal()
    frame = validate_clubhead_face_frame(
        [list(map(float, row)) for row in r_mat], [float(v) for v in n_world]
    )
    assert frame.det_r == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("engine_id", [["mujoco"], {}, {"mujoco": 1}, None, 3])
def test_wrong_type_engine_id_raises_the_contract_error(engine_id: Any) -> None:
    """Review 6383930401 item 2: unhashable ids raised a bare TypeError."""
    r_mat, n_world = _nominal_rotation_and_normal()
    ball = BallLaunchInputV1(
        ball_pos_m=np.array([0.0, 0.0, 0.06]),
        ball_vel_mps=np.array([60.0, -2.0, 12.0]),
        ball_spin_rad_s=np.array([0.0, 255.0, -20.0]),
        clubhead_speed_mps=55.88,
        cor=0.83,
    )
    with pytest.raises(FaceLaunchContractError, match="engine_id"):
        build_validated_launch_state(engine_id, r_mat, n_world, ball)
