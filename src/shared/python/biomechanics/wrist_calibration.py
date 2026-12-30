"""Wrist calibration diagnostics for #17981 in right-handed Z-up SI coordinates.

At neutral the hand and forearm frames coincide. Positive intrinsic YZX
angles follow the right-hand rule on both sides. Y is radioulnar rotation,
Z flexion/extension and X radial/ulnar deviation. These are geometric
coordinates, without subject-specific offsets, solver weights or ROM limits.
Reproduce with pytest tests/unit/biomechanics/test_wrist_calibration.py.
"""

import logging
import math
from dataclasses import dataclass

import numpy as np

from .joint_conventions import (
    RotationConvention,
    matrix_to_orientations,
    orientations_to_matrix,
)

logger = logging.getLogger(__name__)
_MIN_LENGTH_M = 1e-3
_MIN_SINE = 1e-6
_ROT_TOL = 1e-9
_UNIT_TOL = 1e-6


class WristCalibrationError(ValueError):
    """Invalid calibration input."""


class DegenerateForearmError(WristCalibrationError):
    """Unresolved longitudinal axis."""


class InvalidAxisError(WristCalibrationError):
    """Invalid axis or orientation."""


class InvalidHandednessError(WristCalibrationError):
    """Unknown lead/trail configuration."""


class CyclicCalibrationError(WristCalibrationError):
    """Cyclic or excessively deep metadata."""


@dataclass(frozen=True, slots=True)
class ForearmWristFrame:
    rotation_matrix: np.ndarray
    pro_sup_axis: np.ndarray
    forearm_length_m: float
    side: str
    handedness: str

    @property
    def anatomical_side(self) -> str:
        """Return ``left`` or ``right`` from the lead/trail role and handedness."""
        return "left" if (self.side == "lead") == (self.handedness == "RH") else "right"


@dataclass(frozen=True, slots=True)
class WristAngleTriple:
    pro_sup_rad: float
    flex_ext_rad: float
    rad_uln_rad: float
    gimbal_flagged: bool


@dataclass(frozen=True, slots=True)
class AddressGripClockingAudit:
    observable_grip_axis: np.ndarray
    inferred_clocking_rad: float
    uncertainty_rad: float
    source: str
    is_ground_truth: bool


def validate_calibration_metadata(metadata: object, *, max_depth: int = 16) -> int:
    """Return maximum container depth, permitting shared siblings."""
    if type(max_depth) is not int or max_depth < 1:
        raise CyclicCalibrationError("Expected positive integer depth")
    active: set[int] = set()
    stack = [(metadata, False)]
    deepest = 0
    while stack:
        node, leaving = stack.pop()
        if not isinstance(node, (dict, list, tuple)):
            continue
        key = id(node)
        if leaving:
            active.remove(key)
            continue
        if key in active or len(active) >= max_depth:
            raise CyclicCalibrationError("Cyclic or too deeply nested metadata")
        active.add(key)
        deepest = max(deepest, len(active))
        stack.append((node, True))
        children = node.values() if isinstance(node, dict) else node
        stack.extend((child, False) for child in children)
    return deepest


def _number(value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise WristCalibrationError("Expected a real number")
    try:
        x = float(value)
    except OverflowError as exc:
        raise WristCalibrationError("Numeric overflow") from exc
    # Reserve headroom for squares and 3x3 determinants.
    if not math.isfinite(x) or abs(x) > 1e100:
        raise WristCalibrationError("Outside safe numeric range")
    return x


def _array(value: object, *shape: int) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
        if raw.shape != shape:
            raise InvalidAxisError(f"Expected shape {shape}")
        return np.array([_number(x) for x in raw.flat], dtype=np.float64).reshape(shape)
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise InvalidAxisError("Invalid geometric input") from exc


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _rotation(value: object) -> np.ndarray:
    r = _array(value, 3, 3)
    if (
        np.linalg.norm(r.T @ r - np.eye(3)) > _ROT_TOL
        or abs(np.linalg.det(r) - 1) > _ROT_TOL
    ):
        raise InvalidAxisError("Expected a proper orthonormal rotation")
    return _readonly(r)


def _unit(value: object, size: int, tol: float) -> np.ndarray:
    v = _array(value, size)
    length = math.hypot(*v)
    if not 0 <= tol < 1 or not length or abs(length - 1) > tol:
        raise InvalidAxisError("Expected unit length")
    return _readonly(v / length)


def wrap_angle_pi(angle_rad: object) -> float:
    """Wrap a finite angle in radians to the interval [-pi, pi]."""
    angle = _number(angle_rad)
    return math.atan2(math.sin(angle), math.cos(angle))


def quat_to_rotation_matrix(
    quat_wxyz: object, *, unit_tol: float = _UNIT_TOL
) -> np.ndarray:
    """Return the read-only rotation matrix of a unit (w, x, y, z) quaternion."""
    q = _unit(quat_wxyz, 4, _number(unit_tol))
    return _rotation(orientations_to_matrix(q, "quaternion_wxyz"))


def build_forearm_wrist_frame(
    elbow_pos_m: object,
    wrist_pos_m: object,
    epicondylar_axis: object,
    *,
    side: str,
    handedness: object = "RH",
    metadata: object = None,
) -> ForearmWristFrame:
    """Project the transverse landmark onto the plane normal to elbow-to-wrist Y."""
    validate_calibration_metadata(metadata)
    if type(handedness) is not str or handedness not in ("RH", "LH"):
        raise InvalidHandednessError("Expected RH or LH")
    if type(side) is not str or side not in ("lead", "trail"):
        raise InvalidHandednessError("Expected lead or trail")
    delta = _array(wrist_pos_m, 3) - _array(elbow_pos_m, 3)
    length = math.hypot(*delta)
    if length < _MIN_LENGTH_M:
        raise DegenerateForearmError("Forearm shorter than 1 mm")
    y = delta / length
    t = _array(epicondylar_axis, 3)
    scale = float(np.max(np.abs(t)))
    if not scale:
        raise InvalidAxisError("Missing epicondylar direction")
    t /= scale
    x = np.cross(y, t)
    norm = math.hypot(*x)
    if norm <= _MIN_SINE * math.hypot(*t):
        raise InvalidAxisError("Collinear epicondylar direction")
    x /= norm
    r = _rotation(np.column_stack((x, y, np.cross(x, y))))
    return ForearmWristFrame(r, r[:, 1], length, side, handedness)


def _basis(frame: ForearmWristFrame) -> np.ndarray:
    if not isinstance(frame, ForearmWristFrame):
        raise WristCalibrationError("Expected a forearm frame")
    return _rotation(frame.rotation_matrix)


def decompose_wrist_angles(
    forearm_frame: ForearmWristFrame,
    hand_rotation: object,
    *,
    gimbal_margin_rad: float = math.radians(5),
) -> WristAngleTriple:
    """Flag both the YZX middle-angle singularity and the WP1 deviation warning."""
    margin = _number(gimbal_margin_rad)
    if not 0 <= margin < math.pi / 2:
        raise WristCalibrationError("Invalid gimbal margin")
    relative = _basis(forearm_frame).T @ _rotation(hand_rotation)
    result = matrix_to_orientations(relative, "euler", RotationConvention("YZX"))
    pro, flex, dev = map(float, result.values)
    flagged = max(abs(flex), abs(dev)) >= math.pi / 2 - margin
    if flagged:
        logger.debug("Wrist orientation within calibration warning region")
    return WristAngleTriple(pro, flex, dev, flagged)


def audit_address_grip_clocking(
    grip_axis_unit: object,
    wrist_frame: ForearmWristFrame,
    *,
    source: str = "marker_free_inferred",
    uncertainty_rad: float = math.radians(10),
    promote_to_ground_truth: bool = False,
    metadata: object = None,
) -> AddressGripClockingAudit:
    """Measure clocking from +X toward -Z around +Y using the projected grip."""
    validate_calibration_metadata(metadata)
    if type(source) is not str or source not in (
        "marker_free_inferred",
        "calibrated_mocap",
    ):
        raise WristCalibrationError("Unknown provenance")
    u = _number(uncertainty_rad)
    if type(promote_to_ground_truth) is not bool or u < 0:
        raise WristCalibrationError("Invalid promotion or uncertainty")
    if source == "marker_free_inferred" and (
        promote_to_ground_truth or not 0 < u <= math.pi
    ):
        raise WristCalibrationError(
            "Marker-free estimates require uncertainty and cannot be promoted"
        )
    grip = _unit(grip_axis_unit, 3, _UNIT_TOL)
    x, _, z = _basis(wrist_frame).T @ grip
    if math.hypot(x, z) <= _MIN_SINE:
        raise InvalidAxisError("Grip has no resolvable transverse projection")
    return AddressGripClockingAudit(
        grip, math.atan2(-z, x), u, source, promote_to_ground_truth
    )
