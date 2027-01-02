"""Surfing-the-shoulders oval and left/right joint connectors (#18494)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._vectors import UP, FloatArray, point, reject, ring, unit

CONNECTOR_PAIRS = ("knees", "hips", "shoulders", "elbows", "wrists")


@dataclass(frozen=True)
class ShoulderBoard:
    """Oval in the shoulder plane; ``vertices[0]`` is the centre of the fan."""

    center: FloatArray
    normal: FloatArray
    outline: FloatArray
    vertices: FloatArray
    faces: NDArray[np.int64]


def shoulder_board(
    left: ArrayLike,
    right: ArrayLike,
    trunk_base: ArrayLike,
    *,
    overhang: float = 1.3,
    aspect: float = 0.38,
    samples: int = 72,
) -> ShoulderBoard:
    """Oval holding both shoulders; ``trunk_base`` is e.g. mid-hips.
    ``ValueError`` if the shoulders coincide or lie along the trunk axis.
    """
    if not (1.0 <= overhang < np.inf and 0.0 < aspect <= 1.0 and samples >= 8):
        raise ValueError("need overhang >= 1, 0 < aspect <= 1 and samples >= 8")
    a, b = point(left, "left"), point(right, "right")
    center = (a + b) / 2.0
    major = unit(b - a, "shoulder line")
    normal = reject(center - point(trunk_base, "trunk_base"), major, "trunk axis")
    half = overhang * float(np.linalg.norm(b - a)) / 2.0
    angles = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    minor = np.cross(normal, major)
    outline = ring(center, half * major, half * aspect * minor, angles)
    rim = np.arange(1, samples + 1)
    faces = np.column_stack([np.zeros(samples, dtype=np.int64), rim, np.roll(rim, -1)])
    return ShoulderBoard(center, normal, outline, np.vstack([center, outline]), faces)


@dataclass(frozen=True)
class ShoulderSeries:
    """Shoulder-line angles per frame, in degrees."""

    turn_deg: FloatArray  # about world up, unwrapped, zero at address
    tilt_deg: FloatArray  # left-end elevation above horizontal


def shoulder_series(
    left: ArrayLike, right: ArrayLike, address: int = 0
) -> ShoulderSeries:
    """Turn and tilt of the right-to-left line; turn is zero at row ``address``."""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1:] != (3,) or len(a) == 0:
        raise ValueError("left and right must be matching (n, 3) arrays")
    if not 0 <= address < len(a):
        raise ValueError(f"address row {address!r} is outside {len(a)} rows")
    line = a - b
    flat = np.hypot(line[:, 0], line[:, 1])
    if not np.isfinite(line).all() or (flat < 1e-9).any():
        raise ValueError("shoulder line must be finite and not vertical")
    turn = np.degrees(np.unwrap(np.arctan2(line[:, 1], line[:, 0])))
    return ShoulderSeries(turn - turn[address], np.degrees(np.arctan2(line @ UP, flat)))


@dataclass(frozen=True)
class Connector:
    """One left-to-right joint link."""

    name: str
    start: FloatArray
    end: FloatArray


def joint_connectors(
    joints: Mapping[str, ArrayLike], enabled: Sequence[str] = CONNECTOR_PAIRS
) -> list[Connector]:
    """Links from ``left_<pair>``/``right_<pair>`` keys; ``ValueError`` if missing."""
    links = []
    for name in enabled:
        if name not in CONNECTOR_PAIRS:
            raise ValueError(f"unknown connector pair: {name!r}")
        keys = [f"{side}_{name}" for side in ("left", "right")]
        if any(key not in joints for key in keys):
            raise ValueError(f"missing joints for connector {name!r}: {keys}")
        links.append(Connector(name, *(point(joints[k], k) for k in keys)))
    return links
