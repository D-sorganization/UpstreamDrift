"""Golf ball placement at address, shared by every consumer (OSV-3, GCV-13).

There is exactly one definition of where the ball sits at address: the
face-centre contact point offset by one ball radius along the face normal,
resting on the ground. Gaze targets (``motion_matching.gaze``) and ball
rendering must both call :func:`ball_position_at_address`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

# Regulation ball diameter 42.67 mm (R&A / USGA minimum), radius 21.335 mm.
BALL_RADIUS_M: float = 0.021335

# Rules of Golf maximum tee length: 4 in = 101.6 mm (Equipment Rules, 1/2).
# An address ball higher above the ground than this is held by no legal tee.
MAX_TEE_HEIGHT_M: float = 0.1016

#: Float-noise allowance on the tee bounds only (1 nm; no physical burial or
#: float hides inside it, #16120).
_TEE_BOUND_TOL_M = 1e-9


def ball_position_at_address(
    face_centre_m: Sequence[float] | NDArray[np.float64],
    face_normal: Sequence[float] | NDArray[np.float64],
    *,
    ground_height_m: float = 0.0,
    radius_m: float = BALL_RADIUS_M,
) -> NDArray[np.float64]:
    """World position of the ball centre at address.

    The centre is the face-centre contact point offset by ``radius_m`` along
    the unit face normal, then lowered/raised so that it rests on the ground
    (z = ``ground_height_m + radius_m``; Z is up). The horizontal position is
    the face-normal offset of the contact point; a lofted normal's vertical
    component is discarded because a ball on the ground cannot sit higher.

    Preconditions: ``face_centre_m`` and ``face_normal`` are finite 3-vectors,
    the normal is nonzero, ``radius_m`` is positive.
    Postcondition: returned z equals ``ground_height_m + radius_m``.
    """
    centre = np.asarray(face_centre_m, dtype=float)
    normal = np.asarray(face_normal, dtype=float)
    if centre.shape != (3,) or normal.shape != (3,):
        raise ValueError("face centre and face normal must be 3-vectors")
    if not (np.isfinite(centre).all() and np.isfinite(normal).all()):
        raise ValueError("face centre and face normal must be finite")
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        raise ValueError("face normal must be nonzero")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be positive")
    ball = centre + radius_m * normal / length
    ball[2] = ground_height_m + radius_m
    return ball


def address_tee_height_m(
    face_centre_m: Sequence[float] | NDArray[np.float64],
    ground_height_m: float,
    *,
    radius_m: float = BALL_RADIUS_M,
) -> float:
    """Clearance of the address ball's bottom above the lane ground (metres).

    ``tee = face_centre_z - radius_m - ground_height_m``; positive is above
    the ground. Preconditions: ``face_centre_m`` is a finite 3-vector,
    ``ground_height_m`` is finite, ``radius_m`` is positive.
    """
    centre = np.asarray(face_centre_m, dtype=float)
    if centre.shape != (3,) or not np.isfinite(centre).all():
        raise ValueError("face centre must be a finite 3-vector")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be positive")
    if not np.isfinite(ground_height_m):
        raise ValueError("ground_height_m must be finite")
    return float(centre[2]) - float(radius_m) - float(ground_height_m)


def teed_ball_at_address(
    face_centre_m: Sequence[float] | NDArray[np.float64],
    face_normal: Sequence[float] | NDArray[np.float64],
    *,
    ground_height_m: float,
    radius_m: float = BALL_RADIUS_M,
) -> NDArray[np.float64]:
    """Address ball at the face-centre height, held by a legal tee (#16120).

    The replay ball is centred at the address face-centre height (the
    ``capture_impact`` convention), so its bottom sits
    :func:`address_tee_height_m` above the lane's calibrated ground. Fail
    closed outside ``[0, MAX_TEE_HEIGHT_M]``: below zero the ball is buried
    in the ground, above it no legal tee holds it. The error names the
    measured tee height; the ball is never moved to fit.

    Postcondition: :func:`ball_position_at_address` with
    ``ground_height_m = face_centre_z - radius_m``, i.e. the returned ``z``
    equals the face-centre height.
    """
    tee_m = address_tee_height_m(face_centre_m, ground_height_m, radius_m=radius_m)
    if tee_m < -_TEE_BOUND_TOL_M or tee_m > MAX_TEE_HEIGHT_M + _TEE_BOUND_TOL_M:
        where = (
            "the ball is buried below the lane ground"
            if tee_m < 0.0
            else "no legal tee holds the ball (floating)"
        )
        raise ValueError(
            f"address ball tee height {tee_m * 1e3:+.1f} mm is outside "
            f"[0, {MAX_TEE_HEIGHT_M * 1e3:.1f}] mm: {where}"
        )
    centre = np.asarray(face_centre_m, dtype=float)
    return ball_position_at_address(
        centre,
        face_normal,
        ground_height_m=float(centre[2]) - radius_m,
        radius_m=radius_m,
    )


def address_ball_from_landmarks(
    face_centre_m: Sequence[float] | NDArray[np.float64] | None,
    face_normal: Sequence[float] | NDArray[np.float64] | None,
    *,
    ground_height_m: float = 0.0,
    radius_m: float = BALL_RADIUS_M,
) -> NDArray[np.float64]:
    """The one placement helper every renderer uses for the address ball (#12955).

    The ball sits at the club's own face centre at address (whatever the
    club: driver or 7-iron), resting on the ground. Never a recorded capture
    ball and never a stale measurement-point offset.

    Raises ``ValueError`` when the club spec yields no face-centre landmark
    (``face_centre_m`` or ``face_normal`` is ``None``); otherwise delegates to
    :func:`ball_position_at_address` and inherits its contract.
    """
    if face_centre_m is None or face_normal is None:
        raise ValueError(
            "club spec has no face-centre landmark (face centre and face "
            "normal are required to place the address ball)"
        )
    return ball_position_at_address(
        face_centre_m, face_normal, ground_height_m=ground_height_m, radius_m=radius_m
    )


def resolve_ball_visual(
    *,
    enabled: bool,
    position_m: Sequence[float] | NDArray[np.float64] | None,
    source: str,
    face_centre_m: Sequence[float] | NDArray[np.float64] | None = None,
    face_normal: Sequence[float] | NDArray[np.float64] | None = None,
    ground_height_m: float = 0.0,
    radius_m: float = BALL_RADIUS_M,
) -> tuple[NDArray[np.float64], str] | None:
    """World position and source label of the decorative ball, or ``None``.

    ``enabled=False`` returns ``None`` (the caller draws nothing) without
    validating anything else. When ``position_m`` is given (e.g. a
    mocap-matched swing that holds a measured ball, GCV-13 #11719) it is used
    verbatim, labelled ``source``. Otherwise the position is derived from
    ``face_centre_m``/``face_normal`` via :func:`ball_position_at_address`,
    which both must then be given.

    Raises ``ValueError`` when enabled but neither an explicit
    ``position_m`` nor both face-geometry arguments are available, or when
    ``position_m`` is not a finite 3-vector. Postcondition: the returned
    position is a finite 3-vector.
    """
    if not enabled:
        return None
    if position_m is not None:
        pos = np.asarray(position_m, dtype=float)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("ball position_m must be a finite 3-vector")
        return pos, source
    if face_centre_m is None or face_normal is None:
        raise ValueError(
            "resolve_ball_visual needs either position_m or both "
            "face_centre_m and face_normal"
        )
    pos = address_ball_from_landmarks(
        face_centre_m, face_normal, ground_height_m=ground_height_m, radius_m=radius_m
    )
    return pos, source
