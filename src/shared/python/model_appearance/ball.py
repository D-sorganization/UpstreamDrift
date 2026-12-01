"""Golf ball placement at address, shared by every consumer (OSV-3, GCV-13).

There is exactly one definition of where the ball sits at address: the
face-centre contact point offset by one ball radius along the face normal,
resting on the ground. Gaze targets (``motion_matching.gaze``) and ball
rendering must both call :func:`ball_position_at_address`.
"""

from __future__ import annotations

import warnings

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

# Regulation ball diameter 42.67 mm (R&A / USGA minimum), radius 21.335 mm.
BALL_RADIUS_M: float = 0.021335
#: Rules of Golf (Equipment Rules, tees): a tee is at most 4 in (101.6 mm)
#: long, so a teed ball's bottom sits at most that far above the ground.
MAX_TEE_HEIGHT_M: float = 4 * 0.0254


class TeeHeightWarning(UserWarning):
    """A legacy (unsoled) address needs a tee above ``MAX_TEE_HEIGHT_M`` (#16120).

    Structured: ``tee_height_m`` is the measured tee, ``max_tee_height_m`` the
    Rules of Golf cap. Soled documents refuse instead of warning.
    """

    def __init__(self, tee_height_m: float) -> None:
        self.tee_height_m = float(tee_height_m)
        self.max_tee_height_m = MAX_TEE_HEIGHT_M
        super().__init__(
            f"address face centre needs a {tee_height_m * 1e3:.1f} mm tee, above the "
            f"{MAX_TEE_HEIGHT_M * 1e3:.1f} mm Rules of Golf maximum (legacy unsoled "
            "document: replayed, not certifiable)"
        )


def teed_ball_at_address(
    face_centre_m: Sequence[float] | NDArray[np.float64],
    face_normal: Sequence[float] | NDArray[np.float64],
    *,
    ground_height_m: float,
    radius_m: float = BALL_RADIUS_M,
    enforce_max_tee: bool = True,
) -> NDArray[np.float64]:
    """Ball centred at the address face-centre height on the real ground (#16120).

    The tee height is face-centre z minus ``radius_m`` minus ``ground_height_m``.
    Precondition: it lies in ``[0, MAX_TEE_HEIGHT_M]``; otherwise ``ValueError``
    names it, because the ball would be in the ground or above any legal tee.
    With ``enforce_max_tee=False`` (a legacy document that states no club
    sole) a tee above the cap emits :class:`TeeHeightWarning` instead; a buried
    ball always fails. The ball is never moved to fit.
    Postcondition: as :func:`ball_position_at_address` with the ball bottom on
    the tee.
    """
    centre = np.asarray(face_centre_m, dtype=float)
    if centre.shape != (3,) or not np.isfinite(centre).all():
        raise ValueError("face centre must be a finite 3-vector")
    if not np.isfinite(ground_height_m):
        raise ValueError("ground_height_m must be finite")
    resting_z = float(ground_height_m) + radius_m  # ball on the ground: tee 0
    tee_m = float(centre[2]) - resting_z
    if float(centre[2]) < resting_z:
        raise ValueError(
            f"address face centre puts the ball {-tee_m * 1e3:.1f} mm below the "
            "ground; the club address pose is in the ground"
        )
    if tee_m > MAX_TEE_HEIGHT_M and enforce_max_tee:
        raise ValueError(
            f"address face centre needs a {tee_m * 1e3:.1f} mm tee, above the "
            f"{MAX_TEE_HEIGHT_M * 1e3:.1f} mm Rules of Golf maximum"
        )
    if tee_m > MAX_TEE_HEIGHT_M:
        warnings.warn(TeeHeightWarning(tee_m), stacklevel=2)
    return ball_position_at_address(
        centre,
        face_normal,
        ground_height_m=float(centre[2]) - radius_m,
        radius_m=radius_m,
    )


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
