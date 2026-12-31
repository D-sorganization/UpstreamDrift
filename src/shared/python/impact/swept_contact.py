"""Swept club-face/ball contact detection between motion samples (#16082 PR-C1).

A pre-recorded swing only stores the face pose at discrete samples, so a
fast head can pass through the ball between two samples without either
sample showing contact. This module treats the face as a disc (centre,
unit normal, radius) sweeping linearly between two consecutive samples
with the normal interpolated and renormalised, and locates the earliest
time-of-interest where the disc reaches within ``ball_radius_m`` of the
ball centre. The interval must be at most ``MAX_SAMPLE_INTERVAL_S``
(the epic's ``dt <= 1/60 s`` freeze) so the linear pose model stays
bounded; coarser sampling fails closed.

Positions are world-frame SI metres, times SI seconds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from src.shared.python.model_appearance.ball import BALL_RADIUS_M

#: Epic #16082 shared interface freeze: no sweep may span more than this.
MAX_SAMPLE_INTERVAL_S = 1.0 / 60.0

Vector = Sequence[float] | NDArray[np.float64]


def _vector3(value: Vector, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return arr


@dataclass(frozen=True)
class FaceSample:
    """Club-face pose captured at one motion sample (world frame, SI).

    ``face_centre_m`` is the disc centre (also the impulse application
    point for a centre strike); ``face_normal_m`` must already be unit
    (no silent renormalisation at this contract boundary).
    """

    time_s: float
    face_centre_m: NDArray[np.float64]
    face_normal_m: NDArray[np.float64]
    face_radius_m: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_s):
            raise ValueError("time_s must be finite")
        object.__setattr__(
            self, "face_centre_m", _vector3(self.face_centre_m, "face_centre_m")
        )
        normal = _vector3(self.face_normal_m, "face_normal_m")
        if abs(float(np.linalg.norm(normal)) - 1.0) > 1e-9:
            raise ValueError("face_normal_m must be a unit vector")
        object.__setattr__(self, "face_normal_m", normal)
        radius = float(self.face_radius_m)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("face_radius_m must be positive and finite")
        object.__setattr__(self, "face_radius_m", radius)


@dataclass(frozen=True)
class SweptContact:
    """First face-disc/ball-sphere meeting located inside one sample interval."""

    time_s: float
    sample_interval_s: tuple[float, float]
    fraction_in_interval: float
    face_centre_m: NDArray[np.float64]
    face_normal_m: NDArray[np.float64]
    face_velocity_mps: NDArray[np.float64]
    ball_centre_m: NDArray[np.float64]
    contact_point_m: NDArray[np.float64]
    contact_normal_m: NDArray[np.float64]
    closing_speed_mps: float

    def __post_init__(self) -> None:
        for name in (
            "face_centre_m",
            "face_normal_m",
            "face_velocity_mps",
            "ball_centre_m",
            "contact_point_m",
            "contact_normal_m",
        ):
            object.__setattr__(self, name, _vector3(getattr(self, name), name))


def _pose_at(
    before: FaceSample, after: FaceSample, fraction: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    centre = before.face_centre_m + fraction * (
        after.face_centre_m - before.face_centre_m
    )
    normal = before.face_normal_m + fraction * (
        after.face_normal_m - before.face_normal_m
    )
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        raise ValueError("interpolated face normal degenerated (antiparallel samples)")
    return centre, normal / length


def _closest_on_disc(
    point: NDArray[np.float64],
    centre: NDArray[np.float64],
    normal: NDArray[np.float64],
    radius: float,
) -> NDArray[np.float64]:
    offset = point - centre
    in_plane = offset - float(offset @ normal) * normal
    lateral = float(np.linalg.norm(in_plane))
    if lateral > radius:
        in_plane *= radius / lateral
    return centre + in_plane


def _gap(
    before: FaceSample,
    after: FaceSample,
    fraction: float,
    ball_centre: NDArray[np.float64],
    ball_radius: float,
) -> float:
    centre, normal = _pose_at(before, after, fraction)
    closest = _closest_on_disc(ball_centre, centre, normal, before.face_radius_m)
    return float(np.linalg.norm(ball_centre - closest)) - ball_radius


def sweep_face_ball_contact(
    before: FaceSample,
    after: FaceSample,
    *,
    ball_centre_m: Vector,
    ball_radius_m: float = BALL_RADIUS_M,
    substeps: int = 16,
) -> SweptContact | None:
    """Locate the earliest face/ball meeting between two consecutive samples.

    Preconditions: samples strictly increasing with
    ``after.time_s - before.time_s <= MAX_SAMPLE_INTERVAL_S``; ball radius
    positive. Postconditions: the returned contact satisfies
    ``|ball_centre - contact_point| == ball_radius`` to the bisection
    tolerance, lies in ``[before.time_s, after.time_s]``, and reports the
    face-centre velocity of the linear sweep; ``None`` when the swept disc
    never reaches the ball. Contact already present at the first sample is
    reported at ``fraction_in_interval == 0.0`` (carry-over from the
    previous interval).
    """
    dt = float(after.time_s - before.time_s)
    if dt <= 0.0:
        raise ValueError("sample times must increase")
    if dt > MAX_SAMPLE_INTERVAL_S:
        raise ValueError(
            f"sample interval {dt:.6f} s exceeds the 1/60 s sweep limit "
            "of the epic interface freeze"
        )
    radius = float(ball_radius_m)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("ball_radius_m must be positive and finite")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    ball_centre = _vector3(ball_centre_m, "ball_centre_m")

    def gap(fraction: float) -> float:
        return _gap(before, after, fraction, ball_centre, radius)

    displacement = after.face_centre_m - before.face_centre_m
    offset = ball_centre - before.face_centre_m
    travel_sq = float(displacement @ displacement)
    closest_fraction = float(offset @ displacement) / travel_sq if travel_sq else 0.0
    reach = before.face_radius_m + radius

    root: float | None = None
    if gap(0.0) <= 0.0:
        root = 0.0
    else:
        for index in range(substeps):
            low, high = index / substeps, (index + 1) / substeps
            # Discard only intervals whose entire centre segment stays
            # outside the combined bounding spheres, regardless of tilt.
            nearest = min(high, max(low, closest_fraction))
            separation = offset - nearest * displacement
            if float(separation @ separation) > reach * reach:
                continue
            if gap(high) > 0.0:
                # Both entry and exit may lie between the same two probes.
                # A positive gap at the closest centre is inconclusive for
                # a tilted or rotating disc, so minimize the true disc gap.
                if gap(nearest) <= 0.0:
                    high = nearest
                else:
                    minimum = minimize_scalar(
                        gap,
                        bounds=(low, high),
                        method="bounded",
                        options={"xatol": 1e-12},
                    )
                    if not minimum.success:
                        raise ValueError("Could not locate closest face approach")
                    if minimum.fun > 0.0:
                        continue
                    high = float(minimum.x)
            while high - low > 1e-9:
                mid = 0.5 * (low + high)
                if gap(mid) <= 0.0:
                    high = mid
                else:
                    low = mid
            root = high
            break
    if root is None:
        return None

    centre, normal = _pose_at(before, after, root)
    closest = _closest_on_disc(ball_centre, centre, normal, before.face_radius_m)
    separation = ball_centre - closest
    distance = float(np.linalg.norm(separation))
    contact_normal = separation / distance if distance > 1e-12 else normal
    face_velocity = (after.face_centre_m - before.face_centre_m) / dt
    return SweptContact(
        time_s=float(before.time_s) + root * dt,
        sample_interval_s=(float(before.time_s), float(after.time_s)),
        fraction_in_interval=root,
        face_centre_m=centre,
        face_normal_m=normal,
        face_velocity_mps=face_velocity,
        ball_centre_m=ball_centre,
        contact_point_m=closest,
        contact_normal_m=contact_normal,
        closing_speed_mps=float(face_velocity @ contact_normal),
    )


__all__ = [
    "MAX_SAMPLE_INTERVAL_S",
    "FaceSample",
    "SweptContact",
    "sweep_face_ball_contact",
]
