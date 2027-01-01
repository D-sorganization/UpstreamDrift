"""Signed displacement and plane geometry for measured pelvis and chest centers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.sidekick.utils.unit_constants import (
    CENTIMETER_TO_METER,
    INCH_TO_METER,
)

Array = NDArray[np.float64]
Unit = Literal["m", "cm", "in"]
_METRES = {"m": 1.0, "cm": CENTIMETER_TO_METER, "in": INCH_TO_METER}


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class CenterFrame:
    """World directions and the caller's confirmation of their calibration."""

    target: ArrayLike
    toward_ball: ArrayLike
    up: ArrayLike
    confirmed: bool


@dataclass(frozen=True, slots=True, eq=False)
class CenterMotion:
    """Per-frame translations from address along target, ball and up."""

    sway: Array
    thrust: Array
    lift: Array


@dataclass(frozen=True, slots=True, eq=False)
class ReferencePlane:
    """World point in report units and dimensionless unit normal."""

    point: Array
    normal: Array


@dataclass(frozen=True, slots=True, eq=False)
class CenterKinematics:
    """Synchronized traces and world geometry in one display unit."""

    unit: Unit
    pelvis: CenterMotion
    chest: CenterMotion
    sway_gap: Array
    sway_gap_delta: Array
    centers: Array
    planes: Mapping[str, ReferencePlane]

    def project(self, plane: str) -> Array:
        """Project both endpoints of each gap, shape (frames, pelvis/chest, xyz)."""
        ref = self.planes[plane]
        with np.errstate(over="ignore", invalid="ignore"):
            distance = (self.centers - ref.point) @ ref.normal
            projected = self.centers - distance[..., None] * ref.normal
        return _checked(projected, "projection")


def _checked(array: Array, name: str) -> Array:
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


def _coordinates(value: ArrayLike, name: str) -> Array:
    """Check raw values before NumPy promotes mixed booleans to integers."""
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{name} must be unmasked")
    if not isinstance(value, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat
    ):
        raise ValueError(f"{name} contains a boolean")
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    return _checked(array.astype(np.float64), name)


def _vector(value: ArrayLike, name: str) -> Array:
    vector = _coordinates(value, name)
    if vector.shape != (3,):
        raise ValueError(f"{name} must be a 3-vector")
    return vector


def compute_center_kinematics(
    pelvis_m: ArrayLike,
    chest_m: ArrayLike,
    *,
    frame: CenterFrame,
    address_frame: int = 0,
    ground_point_m: ArrayLike = (0, 0, 0),
    unit: Unit = "m",
) -> CenterKinematics:
    """Measure synchronized (N, 3) world positions in metres, N >= 1.

    Supply a confirmed orthonormal frame with an explicit physical up axis.
    Either stance is valid. Each address plane passes through its own center
    at address. The ground contains ground_point_m and is normal to up.
    Positive gap means the chest is farther toward the target than the pelvis.
    """
    if not isinstance(frame, CenterFrame) or frame.confirmed is not True:
        raise ValueError("confirm the coordinate frame before computing signed motion")
    if not isinstance(unit, str) or unit not in _METRES:
        raise ValueError("unit must be m, cm or in")
    axes = np.stack(
        [
            _vector(frame.target, "target"),
            _vector(frame.toward_ball, "toward_ball"),
            _vector(frame.up, "up"),
        ]
    )
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-8, rtol=0):
            raise ValueError("target, toward_ball and up must be orthonormal")
    # The projection formula requires unit normals even within the input tolerance.
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    axes.setflags(write=False)
    ground = _vector(ground_point_m, "ground_point_m")
    pelvis = _coordinates(pelvis_m, "pelvis_m")
    chest = _coordinates(chest_m, "chest_m")
    if (
        pelvis.ndim != 2
        or pelvis.shape[1] != 3
        or chest.shape != pelvis.shape
        or not len(pelvis)
    ):
        raise ValueError(
            "pelvis_m and chest_m must have matching nonempty (N, 3) shapes"
        )
    if (
        isinstance(address_frame, bool)
        or not isinstance(address_frame, (int, np.integer))
        or not 0 <= address_frame < len(pelvis)
    ):
        raise ValueError("address_frame must be a valid frame index")

    scale = _METRES[unit]
    world = np.stack([pelvis, chest], axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = world - world[address_frame]
        motion = _checked((offsets @ axes.T) / scale, "displacement")
        gap = _checked(((chest - pelvis) @ axes[0]) / scale, "sway gap")
        delta = _checked(motion[:, 1, 0] - motion[:, 0, 0], "sway gap delta")
        centers = _checked(world / scale, "centers")
        ground = _checked(ground / scale, "ground point")

    planes = {"ground": ReferencePlane(ground, axes[2])}
    for i, name in enumerate(("pelvis", "chest")):
        anchor = centers[address_frame, i]
        for axis, metric in zip(axes, ("sway", "thrust", "lift"), strict=True):
            planes[f"{name}_{metric}"] = ReferencePlane(anchor, np.asarray(axis))

    return CenterKinematics(
        unit=unit,
        pelvis=CenterMotion(*motion[:, 0].T),
        chest=CenterMotion(*motion[:, 1].T),
        sway_gap=gap,
        sway_gap_delta=delta,
        centers=centers,
        planes=MappingProxyType(planes),
    )
