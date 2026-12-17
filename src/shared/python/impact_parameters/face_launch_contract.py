"""Clubhead face-frame and impact-to-flight launch-state contract (#14563).

SHOW-C7 slice: the boundary between impact extraction and ball-flight
consumers (flight export, ``FlightVideo``, headless loaders).  It accepts a
clubhead orientation, a face normal and the post-impact ball state, checks
them fail-closed, and emits one immutable, SI, Z-up right-handed launch state.

Contract (binding): ``R_club_to_world`` is proper SO(3) to ``1e-9``; the
world face normal is unit and equals ``R @ face_normal_local`` to ``1e-9``
(never renormalized); bool/NaN/Inf are refused before float64 coercion; the
ball leaves into the face's forward half-space.  Checks always raise
:class:`FaceLaunchContractError` (a data boundary, not gated by ``DBC_LEVEL``).
No engine SDK or GUI toolkit is imported here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError

LAUNCH_STATE_SCHEMA_VERSION = "ud.impact_launch_state/1"
COORDINATE_FRAME = "z_up_rh"
UNITS = "SI"
SUPPORTED_ENGINES = frozenset({"mujoco", "drake", "pinocchio"})
DEFAULT_FACE_NORMAL_LOCAL = (1.0, 0.0, 0.0)

SO3_TOL = 1e-9
UNIT_NORM_TOL = 1e-9
NORMAL_MATCH_TOL = 1e-9

PARITY_SO3_TOL_RAD = 1e-6
PARITY_NORMAL_TOL_RAD = 1e-6
PARITY_VEL_TOL_MPS = 1e-4
PARITY_SPIN_TOL_RAD_S = 1e-2

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

__all__ = [
    "COORDINATE_FRAME",
    "BallLaunchInputV1",
    "LAUNCH_STATE_SCHEMA_VERSION",
    "SUPPORTED_ENGINES",
    "ClubheadFaceFrameV1",
    "CrossEngineFaceLaunchParityV1",
    "FaceLaunchContractError",
    "ValidatedLaunchStateV1",
    "build_validated_launch_state",
    "validate_clubhead_face_frame",
    "verify_cross_engine_face_launch_parity",
]


class FaceLaunchContractError(ContractViolationError):
    """A face-frame or launch-state input violates the #14563 contract."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("pre-condition", message, value)


def _require(condition: bool, message: str, value: Any = None) -> None:
    """Fail-closed precondition (never downgraded by ``DBC_LEVEL``)."""
    if not condition:
        raise FaceLaunchContractError(message, value)


def _is_bool(raw: Any) -> bool:
    return isinstance(raw, (bool, np.bool_))


def _contains_bool(raw: Any) -> bool:
    """True for a bool, a bool array, or any bool nested in a sequence.

    ``np.asarray`` promotes a bool mixed with numbers to a numeric dtype, so
    the dtype check alone cannot see it; inspect the raw input first.
    """
    if _is_bool(raw):
        return True
    if isinstance(raw, np.ndarray):
        return raw.dtype.kind == "b"
    if isinstance(raw, (list, tuple)):
        return any(_contains_bool(item) for item in raw)
    return False


def _as_finite_f64_scalar(raw: Any, name: str) -> float:
    """Coerce one real scalar after refusing bool, non-numbers and non-finite."""
    _require(not _is_bool(raw), f"{name} must not be a bool", raw)
    _require(
        isinstance(raw, (int, float, np.integer, np.floating)),
        f"{name} must be a real number",
        type(raw).__name__,
    )
    value = float(raw)
    _require(math.isfinite(value), f"{name} must be finite", value)
    return value


def _as_finite_f64_array(raw: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return a float64 copy after refusing bool values, bad shape, NaN and Inf."""
    _require(not _contains_bool(raw), f"{name} must not be a bool", raw)
    arr = np.asarray(raw)
    _require(arr.dtype.kind in "iuf", f"{name} must be a real numeric array")
    _require(arr.shape == shape, f"{name} must have shape {shape}", arr.shape)
    out = np.array(arr, dtype=np.float64, copy=True)
    _require(bool(np.all(np.isfinite(out))), f"{name} must be finite")
    return out


def _vec(arr: np.ndarray) -> Vec3:
    return (float(arr[0]) + 0.0, float(arr[1]) + 0.0, float(arr[2]) + 0.0)


def _mat(arr: np.ndarray) -> Mat3:
    return (_vec(arr[0]), _vec(arr[1]), _vec(arr[2]))


def _l2_diff(a: Vec3, b: Vec3) -> float:
    return float(np.linalg.norm(np.subtract(a, b)))


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle via ``atan2(|a x b|, a . b)`` (stable near zero)."""
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


def _so3_geodesic(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Rotation angle of ``r_a^T r_b`` via ``atan2(sin, cos)`` (stable near 0)."""
    rel = r_a.T @ r_b
    skew = np.array(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    )
    sin_t = 0.5 * float(np.linalg.norm(skew))
    cos_t = 0.5 * (float(np.trace(rel)) - 1.0)
    return math.atan2(sin_t, cos_t)


@dataclass(frozen=True, slots=True)
class ClubheadFaceFrameV1:
    """A proven-proper clubhead orientation and its unit world face normal."""

    r_club_to_world: Mat3
    face_normal_world: Vec3
    det_r: float
    orthogonality_err_inf: float
    face_normal_norm: float


@dataclass(frozen=True, slots=True)
class BallLaunchInputV1:
    """Raw post-impact ball state and impact scalars, as the extractor reports them.

    Holds caller values unchanged; :func:`build_validated_launch_state` checks
    and copies every field (bool/NaN/Inf refused, shapes and ranges enforced).
    """

    ball_pos_m: Any
    ball_vel_mps: Any
    ball_spin_rad_s: Any
    clubhead_speed_mps: Any
    cor: Any


@dataclass(frozen=True, slots=True)
class ValidatedLaunchStateV1:
    """Immutable SI launch state in the ``z_up_rh`` frame."""

    engine_id: str
    frame: ClubheadFaceFrameV1
    ball_pos_m: Vec3
    ball_vel_mps: Vec3
    ball_spin_rad_s: Vec3
    clubhead_speed_mps: float
    cor: float
    launch_speed_mps: float
    launch_angle_rad: float

    def to_schema_dict(self) -> dict[str, object]:
        """JSON-safe ``ud.impact_launch_state/1`` payload (lists, no -0.0)."""
        return {
            "schema_version": LAUNCH_STATE_SCHEMA_VERSION,
            "coordinate_frame": COORDINATE_FRAME,
            "units": UNITS,
            "engine_id": self.engine_id,
            "r_club_to_world": [list(row) for row in self.frame.r_club_to_world],
            "face_normal_world": list(self.frame.face_normal_world),
            "ball_pos_m": list(self.ball_pos_m),
            "ball_vel_mps": list(self.ball_vel_mps),
            "ball_spin_rad_s": list(self.ball_spin_rad_s),
            "clubhead_speed_mps": self.clubhead_speed_mps,
            "cor": self.cor,
            "launch_speed_mps": self.launch_speed_mps,
            "launch_angle_rad": self.launch_angle_rad + 0.0,
        }


@dataclass(frozen=True, slots=True)
class CrossEngineFaceLaunchParityV1:
    """Residuals between two engines' launch states and the overall verdict."""

    reference_engine: str
    candidate_engine: str
    so3_geodesic_err_rad: float
    face_normal_err_rad: float
    vel_l2_err_mps: float
    spin_l2_err_rad_s: float
    passed: bool


def validate_clubhead_face_frame(
    r_club_to_world: Any,
    face_normal_world: Any,
    face_normal_local: Any = DEFAULT_FACE_NORMAL_LOCAL,
) -> ClubheadFaceFrameV1:
    """Validate a proper SO(3) clubhead frame and its unit world face normal.

    Raises:
        FaceLaunchContractError: on bool/non-finite input, bad shape, a
            non-orthogonal or reflecting matrix, a non-unit normal, or a
            normal inconsistent with ``R @ face_normal_local``.
    """
    r_mat = _as_finite_f64_array(r_club_to_world, "r_club_to_world", (3, 3))
    n_world = _as_finite_f64_array(face_normal_world, "face_normal_world", (3,))
    n_local = _as_finite_f64_array(face_normal_local, "face_normal_local", (3,))
    ortho_err = float(np.max(np.abs(r_mat.T @ r_mat - np.eye(3))))
    _require(ortho_err <= SO3_TOL, "r_club_to_world must be orthogonal", ortho_err)
    det_r = float(np.linalg.det(r_mat))
    _require(abs(det_r - 1.0) <= SO3_TOL, "r_club_to_world det must be +1", det_r)
    norm = float(np.linalg.norm(n_world))
    _require(abs(norm - 1.0) <= UNIT_NORM_TOL, "face_normal_world must be unit", norm)
    mismatch = float(np.max(np.abs(r_mat @ n_local - n_world)))
    _require(
        mismatch <= NORMAL_MATCH_TOL,
        "face_normal_world must equal r_club_to_world @ face_normal_local",
        mismatch,
    )
    return ClubheadFaceFrameV1(_mat(r_mat), _vec(n_world), det_r, ortho_err, norm)


def build_validated_launch_state(
    engine_id: str,
    r_club_to_world: Any,
    face_normal_world: Any,
    ball: BallLaunchInputV1,
    face_normal_local: Any = DEFAULT_FACE_NORMAL_LOCAL,
) -> ValidatedLaunchStateV1:
    """Build an immutable launch state; caller arrays are never mutated.

    Raises:
        FaceLaunchContractError: on an unsupported engine, a ``ball`` that is
            not a :class:`BallLaunchInputV1`, any face-frame defect, or any
            invalid ball field.

    Postconditions: ``launch_speed_mps > 0`` and ``n . v_hat > 0``.
    """
    _require(
        isinstance(engine_id, str),
        "engine_id must be a string",
        type(engine_id).__name__,
    )
    _require(engine_id in SUPPORTED_ENGINES, "engine_id is unsupported", engine_id)
    _require(
        isinstance(ball, BallLaunchInputV1),
        "ball must be a BallLaunchInputV1",
        type(ball).__name__,
    )
    frame = validate_clubhead_face_frame(
        r_club_to_world, face_normal_world, face_normal_local
    )
    pos = _as_finite_f64_array(ball.ball_pos_m, "ball_pos_m", (3,))
    vel = _as_finite_f64_array(ball.ball_vel_mps, "ball_vel_mps", (3,))
    spin = _as_finite_f64_array(ball.ball_spin_rad_s, "ball_spin_rad_s", (3,))
    speed = _as_finite_f64_scalar(ball.clubhead_speed_mps, "clubhead_speed_mps")
    cor_f = _as_finite_f64_scalar(ball.cor, "cor")
    _require(speed > 0.0, "clubhead_speed_mps must be > 0", speed)
    _require(0.0 < cor_f <= 1.0, "cor must lie in (0, 1]", cor_f)
    _require(pos[2] >= 0.0, "ball_pos_m[2] must be >= 0 (ground)", float(pos[2]))
    launch_speed = float(np.linalg.norm(vel))
    _require(launch_speed > 0.0, "launch_speed_mps must be > 0", launch_speed)
    alignment = float(np.dot(np.asarray(frame.face_normal_world), vel)) / launch_speed
    _require(
        alignment > 0.0, "ball must leave into the face forward half-space", alignment
    )
    launch_angle = math.atan2(float(vel[2]), math.hypot(float(vel[0]), float(vel[1])))
    return ValidatedLaunchStateV1(
        engine_id=engine_id,
        frame=frame,
        ball_pos_m=_vec(pos),
        ball_vel_mps=_vec(vel),
        ball_spin_rad_s=_vec(spin),
        clubhead_speed_mps=speed,
        cor=cor_f,
        launch_speed_mps=launch_speed,
        launch_angle_rad=launch_angle,
    )


def verify_cross_engine_face_launch_parity(
    reference: ValidatedLaunchStateV1,
    candidate: ValidatedLaunchStateV1,
) -> CrossEngineFaceLaunchParityV1:
    """Compare two engines' launch states; ``passed`` iff every residual fits.

    Raises:
        FaceLaunchContractError: if either argument is not a validated state
            or both come from the same engine.
    """
    for label, state in (("reference", reference), ("candidate", candidate)):
        _require(
            isinstance(state, ValidatedLaunchStateV1),
            f"{label} must be a ValidatedLaunchStateV1",
            type(state).__name__,
        )
    _require(
        reference.engine_id != candidate.engine_id,
        "parity needs two distinct engines",
        reference.engine_id,
    )
    ref_frame, cand_frame = reference.frame, candidate.frame
    so3_err = _so3_geodesic(
        np.asarray(ref_frame.r_club_to_world), np.asarray(cand_frame.r_club_to_world)
    )
    normal_err = _angle_between(
        np.asarray(ref_frame.face_normal_world),
        np.asarray(cand_frame.face_normal_world),
    )
    vel_err = _l2_diff(reference.ball_vel_mps, candidate.ball_vel_mps)
    spin_err = _l2_diff(reference.ball_spin_rad_s, candidate.ball_spin_rad_s)
    passed = (
        so3_err <= PARITY_SO3_TOL_RAD
        and normal_err <= PARITY_NORMAL_TOL_RAD
        and vel_err <= PARITY_VEL_TOL_MPS
        and spin_err <= PARITY_SPIN_TOL_RAD_S
    )
    return CrossEngineFaceLaunchParityV1(
        reference_engine=reference.engine_id,
        candidate_engine=candidate.engine_id,
        so3_geodesic_err_rad=so3_err,
        face_normal_err_rad=normal_err,
        vel_l2_err_mps=vel_err,
        spin_l2_err_rad_s=spin_err,
        passed=passed,
    )
