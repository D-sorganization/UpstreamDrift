"""Direct wrist inference from calibrated RW3 poses (#17843).

The YZX order separates inferred long-axis twist from wrist flexion and
deviation. This is a kinematic model, separate from the ISB ZXY readout.
See docs/motion_pipeline/rw3_wrist.md for the calibration and error model.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.conventions import finite_scalar, real_array
from src.shared.python.biomechanics.joint_conventions import (
    RotationConvention,
    matrix_to_orientations,
    orientations_to_matrix,
)

from .wrist import SIDE_SIGN, check_side

if TYPE_CHECKING:
    from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WristSample:
    """Flexion, radial deviation and inferred pronation, in radians."""

    angles_rad: tuple[float, float | None, float | None]
    half_width_rad: tuple[float, float, float]
    flagged: bool


@dataclass(frozen=True, slots=True)
class WristSeries:
    """Samples in input order. The pronation estimate carries no verdict."""

    samples: tuple[WristSample, ...]
    side: str
    pronation_source: Literal["inferred_model_dependent"] = field(
        default="inferred_model_dependent", init=False
    )
    flagged_fraction: float = field(init=False)

    def __post_init__(self) -> None:
        check_side(self.side)
        if not self.samples:
            raise ValueError("Expected wrist samples")
        fraction = sum(s.flagged for s in self.samples) / len(self.samples)
        object.__setattr__(self, "flagged_fraction", fraction)


def _array(value: object, name: str) -> Array:
    if not isinstance(value, np.ndarray) and any(
        isinstance(v, (bool, np.bool_)) for v in np.asarray(value, dtype=object).flat
    ):
        raise ValueError(f"Boolean in {name}")
    a = np.asarray(real_array(value, name), dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError(f"Expected finite nonempty {name}")
    return a


def _rotation(value: object, shape: tuple[int, ...]) -> Array:
    a = _array(value, "rotation")
    if a.shape != shape:
        raise ValueError(f"Expected rotation shape {shape}")
    return orientations_to_matrix(a, "matrix")


def _unit(a: Array) -> Array:
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-8):
        raise ValueError("Coincident or parallel landmarks")
    return a / length


def _basis(proximal: Array, transverse: Array) -> Array:
    """Project the transverse line into the plane normal to Y."""
    y = _unit(proximal)
    x = _unit(np.asarray(np.cross(y, _unit(transverse)), dtype=float))
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _sample(angles: Array, locked: bool, neutral: float, elbow: float) -> WristSample:
    flex, radial, twist = map(float, angles)
    margin = math.pi / 2 - abs(flex)
    flagged = locked or margin <= max(math.radians(2), neutral)
    # Longitude span of a spherical cap centred at latitude flex.
    outer = (
        math.pi
        if locked or margin <= neutral
        else math.asin(min(1.0, math.sin(neutral) / math.cos(flex)))
    )
    return WristSample(
        (flex, None if locked else radial, None if locked else twist),
        (neutral, outer, min(math.pi, outer + elbow)),
        flagged,
    )


def radial_positive_angles(raw_yzx_rad: Array, side: str) -> Array:
    """Map proximal-Y Wu angles to flexion, radial deviation and twist in radians.

    For the left wrist, positive raw X is radial and positive Y is supination.
    For the right, positive raw X is ulnar and positive Y is pronation.
    """
    signs = SIDE_SIGN[check_side(side)]
    raw = _array(raw_yzx_rad, "YZX angles")
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("Expected (frames, 3) YZX angles")
    return np.asarray(raw[:, [1, 2, 0]] * signs * [1, -1, 1], dtype=float)


def decompose_wrist(
    ulna_world: Array,
    hand_world: Array,
    side: str,
    *,
    neutral_rad: float,
    epicondylar_rad: float,
) -> WristSeries:
    """Resolve paired (N,3,3) proper matrices with explicit angular error limits."""
    neutral = finite_scalar(neutral_rad, "neutral_rad")
    elbow = finite_scalar(epicondylar_rad, "epicondylar_rad")
    if not (0 <= neutral < math.pi / 2 and 0 <= elbow < math.pi / 2):
        raise ValueError("Perturbations must be in [0, π/2) radians")
    u = _array(ulna_world, "ulna")
    if u.ndim != 3:
        raise ValueError("Expected a series of rotations")
    relative = _rotation(u, (len(u), 3, 3)).swapaxes(1, 2) @ _rotation(
        hand_world, u.shape
    )
    result = matrix_to_orientations(relative, "euler", RotationConvention("YZX"))
    angles = radial_positive_angles(result.values, side)
    return WristSeries(
        tuple(
            _sample(a, bool(s), neutral, elbow)
            for a, s in zip(angles, result.singular, strict=True)
        ),
        side,
    )


def _movement(
    stream: "RW3Trajectory", name: str, neutral: Array
) -> tuple[Array, Array]:
    """World rigid motion from the digitized pose to each measured pose."""
    mount = stream.sensor_frames.get(name)
    if mount is None:
        raise ValueError("Missing sensor mount")
    r0 = neutral[:3, :3] @ _rotation(mount.rotation, (3, 3))
    p = _array(mount.position_m, "sensor origin")
    if p.shape != (3,):
        raise ValueError("Expected sensor XYZ")
    origin = neutral[:3, 3] + neutral[:3, :3] @ p
    try:
        xyz = [f.markers[name] for f in stream.frames]
        measured = [row[name] for row in stream.rotations]
    except KeyError as exc:
        raise ValueError("Missing segment") from exc
    if any(m.occluded for m in xyz):
        raise ValueError("Cannot infer through occlusion")
    delta = _rotation(measured, (len(xyz), 3, 3)) @ r0.T
    return delta, _array([(m.x, m.y, m.z) for m in xyz], "origins") - delta @ origin


def rw3_wrist(
    stream: "RW3Trajectory",
    side: str,
    neutral_points_m: Mapping[str, object],
    *,
    arm: str,
    hand: str,
    mount_convention: Literal["sensor_in_neutral"],
    neutral_rad: float,
    epicondylar_rad: float,
) -> WristSeries:
    """Use world digitizations and caller-confirmed sensor-in-neutral mounts."""
    sign = SIDE_SIGN[check_side(side)][1]
    if arm == hand or mount_convention != "sensor_in_neutral":
        raise ValueError(
            "Require distinct segments and confirmed sensor-in-neutral mounts"
        )
    rate = finite_scalar(stream.rate_hz, "sample rate")
    if (
        rate <= 0
        or len(stream.frames) - stream.declared_samples not in (0, 1)
        or any(
            frame.frame_index != i or frame.timestamp != i / rate
            for i, frame in enumerate(stream.frames)
        )
    ):
        raise ValueError("Expected unmodified RW3 sample clock")
    neutral = _array(stream.neutral_frame, "neutral frame")
    if neutral.shape != (4, 4) or not np.array_equal(neutral[3], [0, 0, 0, 1]):
        raise ValueError("Expected a homogeneous neutral frame")
    _rotation(neutral[:3, :3], (3, 3))

    def pair(key: str) -> tuple[Array, Array]:
        pts = _array([neutral_points_m.get(key + k) for k in "ab"], key)
        if pts.shape != (2, 3):
            raise ValueError(f"Expected {key}a/b world points in metres")
        return pts.mean(axis=0), sign * (pts[0] - pts[1])

    elbow, epicondyles = pair("EL")
    wrist, styloids = pair("WR")
    mc, knuckles = pair("MC")
    hand0 = _basis(wrist - mc, _unit(styloids) + _unit(knuckles))
    a, ta = _movement(stream, arm, neutral)
    h, th = _movement(stream, hand, neutral)
    forearm = _basis((a @ elbow + ta) - (h @ wrist + th), a @ epicondyles)
    return decompose_wrist(
        forearm,
        h @ hand0,
        side,
        neutral_rad=neutral_rad,
        epicondylar_rad=epicondylar_rad,
    )


def cmu_ablation_rad(
    shoulder: Array, elbow: Array, wra: Array, wrb: Array, frm: Array
) -> Array:
    """Signed axial model error after hiding FRM, registered on sample zero."""
    points = [_array(a, "CMU marker") for a in (shoulder, elbow, wra, wrb, frm)]
    shape = points[0].shape
    if len(shape) != 2 or shape[1] != 3 or any(p.shape != shape for p in points):
        raise ValueError("Expected aligned (N,3) markers")
    sho, el, a, b, tracker = points
    axis = el - (a + b) / 2
    full = _basis(axis, tracker - el)
    reduced = _basis(axis, sho - el)
    delta = full.swapaxes(1, 2) @ reduced
    registered = delta @ delta[0].T
    return np.arctan2(registered[:, 0, 2], registered[:, 0, 0])
