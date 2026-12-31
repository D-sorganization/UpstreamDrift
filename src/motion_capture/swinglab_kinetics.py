"""Swing planes and net club force from clubhead and grip paths (#17936).

Inputs are ``(N, 3)`` positions in metres with +Z up and +X toward the target;
a missing frame is NaN and is never filled. The viewer's ``kinetics.mjs`` repeats
this arithmetic offline and a test holds the two together. Method, assumptions
and limits: ``docs/motion_pipeline/swinglab_planes.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType

import numpy as np

from src.shared.python.biomechanics.conventions import fit_functional_swing_plane
from src.shared.python.core.constants import GRAVITY
from src.shared.python.motion_matching.club_models import club_solids, from_database

#: Share of the window that must be measured for a functional plane.
MIN_COVERAGE = 2 / 3
#: Half-window bend over perpendicular residual, as in ``planes.mjs``.
BEND_TO_RESIDUAL = 6.0
KINETICS_SOURCE = "Derived (Club Preset)"


@dataclass(frozen=True)
class ClubInertialPreset:
    """Rigid club: mass, balance point above the head center, central inertia."""

    name: str
    mass_kg: float
    com_offset_m: float
    #: Heel-toe, shaft and face-back axes through the center of mass.
    principal_moi_kg_m2: tuple[float, float, float]

    def __post_init__(self) -> None:
        moi = self.principal_moi_kg_m2
        values = (self.mass_kg, self.com_offset_m, *moi)
        if len(moi) != 3 or not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Preset mass, offset and inertia must be positive")
        if 2 * max(moi) > sum(moi) * (1 + 1e-9):
            raise ValueError("Principal inertia breaks the triangle inequality")

    @classmethod
    def from_club(cls, club_id: str) -> ClubInertialPreset:
        """Combine the head, shaft and grip solids of a club database entry."""
        solids = club_solids(club_id, from_database(club_id))
        mass = np.array([s["mass_kg"] for s in solids])
        height = np.array([-s["placement"][1][3] for s in solids])
        balance = float(mass @ height / mass.sum())
        moi = np.sum([np.diag(s["inertia_com_kg_m2"]) for s in solids], axis=0)
        moi = moi + mass @ (height - balance) ** 2 * np.array([1.0, 0.0, 1.0])
        heel_toe, shaft, face_back = (float(value) for value in moi)
        return cls(club_id, float(mass.sum()), balance, (heel_toe, shaft, face_back))


CLUB_PRESETS: Mapping[str, ClubInertialPreset] = MappingProxyType(
    {
        club_id: ClubInertialPreset.from_club(club_id)
        for club_id in ("driver", "3_wood", "7_iron", "sand_wedge")
    }
)


@dataclass(frozen=True)
class ExecutionPlane:
    """Least-squares plane; ``direction_deg`` is None until the frame is confirmed."""

    normal: np.ndarray
    inclination_deg: float
    direction_deg: float | None
    samples: int
    rms_mm: float


@dataclass(frozen=True)
class OsculatingPlanes:
    """Clubhead velocity and unit normal per frame; NaN where undetermined."""

    velocity_mps: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True)
class ClubWrench:
    """Net force and net couple on the club at the grip point, in world axes."""

    force_n: np.ndarray
    couple_nm: np.ndarray
    source: str = KINETICS_SOURCE


def _path(points: object, rate: float = 1.0) -> np.ndarray:
    path = np.asarray(points, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 5:
        raise ValueError("Path must have shape (N, 3) with N >= 5")
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError("Sample rate must be positive and finite")
    return path


def _pair(clubhead: object, grip: object, rate: float = 1.0) -> list[np.ndarray]:
    paths = [_path(clubhead, rate), _path(grip, rate)]
    if paths[0].shape != paths[1].shape:
        raise ValueError("Clubhead and grip must have the same shape")
    return paths


def _stencil(path: np.ndarray, *weights: tuple[float, ...]) -> list[np.ndarray]:
    """Centered five-point sums relative to the middle sample; NaN at both ends."""
    out = np.full((len(weights), *path.shape), np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(path, 5, axis=0)
    out[:, 2:-2] = np.einsum("wk,nik->wni", weights, windows - windows[..., 2:3])
    return list(out)


def _derivatives(path: np.ndarray, rate: float) -> list[np.ndarray]:
    """Velocity and acceleration of the local least-squares quadratic."""
    first, second = _stencil(path, (-2, -1, 0, 1, 2), (2, -1, -2, -1, 2))
    return [first * rate / 10, second * rate**2 / 7]


def shaft_horizontal_window(
    clubhead: object, grip: object, seed: int
) -> tuple[int, int]:
    """Return the first and last frame around ``seed`` with the head below the grip.

    These bound Kwon's execution zone: shaft horizontal in the downswing (P6)
    to shaft horizontal in the follow-through (P8). Raises ``ValueError`` when
    the shaft does not pass horizontal on both sides.
    """
    head, hands = _pair(clubhead, grip)
    drop = (head - hands)[:, 2]
    if not 0 <= seed < len(drop) or not drop[seed] < 0:
        raise ValueError("Seed must be a measured frame with the head below the grip")
    above, below = np.flatnonzero(drop >= 0), np.flatnonzero(drop < 0)
    before, after = above[above < seed], above[above > seed]
    if not before.size or not after.size:
        raise ValueError("The shaft is not horizontal on both sides of the seed")
    zone = below[(below > before[-1]) & (below < after[0])]
    return int(zone[0]), int(zone[-1])


def fit_execution_plane(
    clubhead: object, window: tuple[int, int], rate: float, *, frame_confirmed: bool
) -> ExecutionPlane:
    """Fit the measured clubhead samples of an inclusive frame window."""
    head, (start, end) = _path(clubhead, rate), window
    if not (start >= 0 and end < len(head) and end - start >= 2):
        raise ValueError("The window must hold at least three recorded frames")
    frames = np.arange(start, end + 1)
    frames = frames[np.isfinite(head[frames]).all(axis=1)]
    if len(frames) < MIN_COVERAGE * (end - start + 1):
        raise ValueError("The window needs two thirds of its frames measured")
    clock = frames / rate
    plane = fit_functional_swing_plane(clock, head[frames], (clock[0], clock[-1]))
    x, y, z = plane.normal
    level = math.hypot(x, y)
    known = frame_confirmed and level > 1e-6
    # The horizontal line of the plane, taken toward the target; right is positive.
    line = math.degrees(math.atan(x / y)) if y else math.copysign(90.0, x)
    return ExecutionPlane(
        normal=plane.normal,
        inclination_deg=math.degrees(math.atan2(level, abs(z))),
        direction_deg=line if known else None,
        samples=len(frames),
        rms_mm=1000 * plane.rms_m,
    )


def osculating_planes(clubhead: object, rate: float) -> OsculatingPlanes:
    """Instantaneous swing plane from clubhead velocity and acceleration."""
    head = _path(clubhead, rate)
    velocity, accel = _derivatives(head, rate)
    axis = np.cross(velocity, accel)
    speed, area = (np.linalg.norm(v, axis=1) for v in (velocity, axis))
    with np.errstate(invalid="ignore", divide="ignore"):
        tangent = velocity / speed[:, None]
        spread = np.zeros(len(head))
        for weights, scale in (((-1, 2, 0, -2, 1), 10), ((1, -4, 6, -4, 1), 70)):
            miss = _stencil(head, weights)[0]
            along = np.einsum("ij,ij->i", miss, tangent)
            spread += ((miss**2).sum(1) - along**2) / scale
        variance = np.maximum(spread, 0) / 4
        steps = np.diff(head, axis=0)
        turns = np.cross(steps[:-1], steps[1:])
        stable = (speed > 1e-6) & (area > 1e-6 * speed**3)
        stable &= area > 1e-6 * speed * np.linalg.norm(accel, axis=1)
        for i in np.flatnonzero(stable):
            floor = max(variance[i], np.nanmean(variance[max(0, i - 2) : i + 3]))
            bend = 2 * area[i] / (speed[i] * rate**2)
            stable[i] = bend > BEND_TO_RESIDUAL * math.sqrt(floor) and bool(
                (turns[i - 2 : i + 1] @ axis[i] > 0).all()
            )
        normal = np.where(stable[:, None], axis / area[:, None], np.nan)
    return OsculatingPlanes(velocity, normal)


def club_net_wrench(
    clubhead: object, grip: object, rate: float, preset: ClubInertialPreset
) -> ClubWrench:
    """Newton-Euler wrench the golfer applies at the grip, weight removed.

    Two points fix the shaft line only, so spin about the shaft is left out and
    the two transverse inertias are averaged.
    """
    head, hands = _pair(clubhead, grip, rate)
    shaft = hands - head
    length = np.linalg.norm(shaft, axis=1, keepdims=True)
    if (length < 1e-6).any():
        raise ValueError("Clubhead and grip must be apart")
    shaft = shaft / length
    center = head + preset.com_offset_m * shaft
    lift = np.array([0.0, 0.0, GRAVITY])
    force = preset.mass_kg * (_derivatives(center, rate)[1] + lift)
    heel_toe, _, face_back = preset.principal_moi_kg_m2
    spin_up = np.cross(shaft, _derivatives(shaft, rate)[1])
    couple = (heel_toe + face_back) / 2 * spin_up - np.cross(hands - center, force)
    return ClubWrench(force, couple)


def decompose_force(
    force: np.ndarray, velocity: np.ndarray, normal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split force into tangential, radial and normal vectors of the ISP.

    ``normal`` must be the unit ISP normal, perpendicular to ``velocity``.
    """
    speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        tangent = velocity / speed
    if (np.abs(np.einsum("...i,...i", tangent, normal)) > 1e-6).any():
        raise ValueError("The ISP normal must be perpendicular to the velocity")
    axes = (tangent, np.cross(normal, tangent), normal)
    tangential, radial, across = (
        np.einsum("...i,...i", force, axis)[..., None] * axis for axis in axes
    )
    return tangential, radial, across
