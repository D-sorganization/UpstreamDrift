"""Ball, tee and clubhead at address (#18407).

Course frame: ground at z = 0, the target is toward -y, so "behind the ball" is +y.
``head`` is the world vertices of the drawn clubhead at the address frame.
The ball centre must lie within the head's vertical span, allowing only the
existing 1 micrometre numerical tolerance. This bounding-box check rejects
floating heads; it does not establish face contact or qualify a render.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.ball import BALL_RADIUS_M

Array = NDArray[np.float64]

TEE_RANGE_M = {"driver": (0.035, 0.055), "iron": (0.0, 0.0)}
MAX_GAP_M = {"driver": 0.05, "iron": 0.15}
DRIVER_GAP_M = 0.008
LATERAL_SLACK_M = 0.02
_TOL_M = 1e-6
VERTICAL_SLACK_M = _TOL_M  # Numerical roundoff only, not physical separation.


def _head(club: str, head: Array) -> Array:
    if club not in TEE_RANGE_M:
        raise ValueError(f"club must be one of {sorted(TEE_RANGE_M)}, got {club!r}")
    points = np.asarray(head, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not len(points):
        raise ValueError("head must be a non-empty (n, 3) array")
    if not np.isfinite(points).all():
        raise ValueError("head vertices must be finite")
    return points


def _ball(ball: Sequence[float] | Array) -> Array:
    centre = np.asarray(ball, dtype=float)
    if centre.shape != (3,):
        raise ValueError(f"ball must be a finite (3,) vector, got shape {centre.shape}")
    if not np.isfinite(centre).all():
        raise ValueError("ball coordinates must be finite")
    return centre


def address_ball(
    club: str, head: Array, strike_xy: Sequence[float] = (0.0, 0.0)
) -> Array:
    """Ball centre at address.

    A driver ball goes just ahead of the face, on a tee at face-centre height
    (clamped to the realistic band). An iron ball rests on the turf at the
    strike point of the fitted swing.
    """
    points = _head(club, head)
    x, y = float(strike_xy[0]), float(strike_xy[1])
    if club != "driver":
        return np.array([x, y, BALL_RADIUS_M])
    low, high = TEE_RANGE_M[club]
    centre_z = 0.5 * (points[:, 2].min() + points[:, 2].max())
    tee = float(np.clip(centre_z - BALL_RADIUS_M, low, high))
    y = min(y, float(points[:, 1].min()) - BALL_RADIUS_M - DRIVER_GAP_M)
    return np.array([x, y, BALL_RADIUS_M + tee])


def tee_height(ball: Sequence[float] | Array) -> float:
    """Height of the underside of the ball above the ground, metres."""
    centre = _ball(ball)
    return float(centre[2]) - BALL_RADIUS_M


def check_address_geometry(club: str, ball: Sequence[float], head: Array) -> list[str]:
    """Return geometry problems; an empty list passes these bounds only.

    Preconditions: ball is a finite shape-(3,) vector and head is a finite,
    non-empty (n, 3) array. Invalid inputs raise ``ValueError`` before geometry
    calculations. The vertical bound uses the head's world-space z extent,
    with ``_TOL_M`` for numerical roundoff only.
    """
    points = _head(club, head)
    centre = _ball(ball)
    problems = []
    low, high = TEE_RANGE_M[club]
    if not low - _TOL_M <= tee_height(centre) <= high + _TOL_M:
        problems.append(
            f"{club} tee height {tee_height(centre) * 1e3:.0f} mm is outside "
            f"{low * 1e3:.0f}-{high * 1e3:.0f} mm"
        )
    gap = float(points[:, 1].min() - centre[1]) - BALL_RADIUS_M
    if gap < -_TOL_M:
        problems.append(f"clubhead overlaps the ball by {-gap * 1e3:.0f} mm")
    if gap > MAX_GAP_M[club]:
        problems.append(f"clubhead is {gap * 1e3:.0f} mm behind the ball, too far")
    left, right = points[:, 0].min(), points[:, 0].max()
    if not left - LATERAL_SLACK_M <= centre[0] <= right + LATERAL_SLACK_M:
        problems.append("clubhead is beside the ball, not behind it")
    bottom, top = float(points[:, 2].min()), float(points[:, 2].max())
    if centre[2] < bottom - VERTICAL_SLACK_M:
        problems.append(
            f"clubhead vertical span is {(bottom - centre[2]) * 1e3:.3f} mm above the ball"
        )
    elif centre[2] > top + VERTICAL_SLACK_M:
        problems.append(
            f"clubhead vertical span is {(centre[2] - top) * 1e3:.3f} mm below the ball"
        )
    return problems


HEAD_GEOM = "visual_vmesh_10_head"


def clubhead_at(static: Mapping[str, Any], positions: Array, rotations: Array) -> Array:
    """World vertices of the drawn clubhead for one exported render frame.

    ``positions`` is (geoms, 3) and ``rotations`` (geoms, 9), in the order of
    ``static["geoms"]``.
    """
    names = [g["name"] for g in static["geoms"]]
    if HEAD_GEOM not in names:
        raise ValueError(f"export has no clubhead geom {HEAD_GEOM!r}")
    index = names.index(HEAD_GEOM)
    verts = np.asarray(static["geoms"][index]["verts"], dtype=float)
    return verts @ rotations[index].reshape(3, 3).T + positions[index]


def require_address_geometry(club: str, ball: Sequence[float], head: Array) -> None:
    """Raise ``ValueError`` naming every address-geometry problem."""
    problems = check_address_geometry(club, ball, head)
    if problems:
        raise ValueError("address geometry: " + "; ".join(problems))
