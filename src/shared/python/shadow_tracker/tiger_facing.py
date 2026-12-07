"""Tiger 2000 broadcast-facing authority (#16056, Refs #15837).

The #15837 showcase rendered the posed MuJoCo golfer from behind, 180 degrees
from the broadcast, because the camera azimuth came from a sign note measured
backwards. This module replaces that note with a convention read off MuJoCo's
own free camera and a facing read off the pinned detector observation, so the
facing is computed rather than remembered.

Convention, measured by rendering unit spheres on the world axes and reading
the pixel columns back (MuJoCo 3.4.0 ``MjvCamera``, elevation 0): azimuth 0
looks down ``+X`` with image right ``-Y``; 90 down ``+Y`` right ``+X``; 180
down ``-X`` right ``+Y``; -90 down ``-Y`` right ``-X``. So
``view(az) = (cos az, sin az)``, ``right(az) = (sin az, -cos az)``, camera
``distance`` behind the look-at point along ``-view``.
"""

from __future__ import annotations

import math
from typing import Final, Literal

from . import _validation as _v

SourceFacing = Literal["left", "right"]
ViewSide = Literal["front", "behind"]

#: a facing axis shorter than this carries no usable horizontal direction
_MIN_HORIZONTAL_AXIS: Final[float] = 1.0e-9
#: azimuth offset from the facing axis that satisfies each (facing, side) pair:
#: the facing reads across the image (right needs sin(az-phi) > 0) while the
#: front stays visible (needs cos(az-phi) < 0); the arc bisector is taken
_VIEW_OFFSET_DEG: Final[dict[tuple[str, str], float]] = {
    ("left", "front"): 225.0,
    ("right", "front"): 135.0,
    ("left", "behind"): 315.0,
    ("right", "behind"): 45.0,
}


def _axis(point: tuple[float, float], label: str) -> tuple[float, float]:
    """Return finite ``point``, or raise if it has no horizontal direction."""
    x = _v.check_strict_float(point[0], label)
    y = _v.check_strict_float(point[1], label)
    if math.hypot(x, y) < _MIN_HORIZONTAL_AXIS:
        raise ValueError(f"no finite horizontal facing axis for {label}, got {point!r}")
    return x, y


def screen_right_xy(azimuth_deg: float) -> tuple[float, float]:
    """World-horizontal unit vector pointing to the right edge of the image."""
    az = math.radians(_v.check_strict_float(azimuth_deg, "azimuth_deg"))
    return math.sin(az), -math.cos(az)


def camera_view_xy(azimuth_deg: float) -> tuple[float, float]:
    """World-horizontal unit vector along the direction the camera looks."""
    az = math.radians(_v.check_strict_float(azimuth_deg, "azimuth_deg"))
    return math.cos(az), math.sin(az)


def camera_basis_deg(
    azimuth_deg: float, elevation_deg: float = 0.0
) -> tuple[tuple[float, float, float], ...]:
    """Row-major world-to-camera rotation ``(right, down, forward)``.

    Postcondition: orthonormal rows, so they can be handed to
    ``projection.PinholeCameraModel`` and reproduce the free camera's pixels.
    """
    az = math.radians(_v.check_strict_float(azimuth_deg, "azimuth_deg"))
    el = math.radians(_v.check_strict_float(elevation_deg, "elevation_deg"))
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    right, forward = (sa, -ca, 0.0), (ce * ca, ce * sa, -se)
    down = (
        forward[1] * right[2] - forward[2] * right[1],
        forward[2] * right[0] - forward[0] * right[2],
        forward[0] * right[1] - forward[1] * right[0],
    )
    return right, down, forward


def facing_azimuth_deg(facing_xy: tuple[float, float]) -> float:
    """Azimuth of the model's horizontal facing axis, in ``[0, 360)`` degrees."""
    x, y = _axis(facing_xy, "facing_xy")
    return math.degrees(math.atan2(y, x)) % 360.0


def screen_facing(facing_xy: tuple[float, float], azimuth_deg: float) -> SourceFacing:
    """Screen side the model faces from ``azimuth_deg``.

    Raises:
        ValueError: the axis is exactly edge-on, so the render carries no
            left/right information to read.
    """
    x, y = _axis(facing_xy, "facing_xy")
    rx, ry = screen_right_xy(azimuth_deg)
    across = x * rx + y * ry
    if abs(across) < _MIN_HORIZONTAL_AXIS:
        raise ValueError("facing axis is exactly edge-on; no screen facing to read")
    return "right" if across > 0.0 else "left"


def shows_face(facing_xy: tuple[float, float], azimuth_deg: float) -> bool:
    """True when the camera sits on the side the model faces, so its front shows."""
    x, y = _axis(facing_xy, "facing_xy")
    vx, vy = camera_view_xy(azimuth_deg)
    return (x * vx + y * vy) < 0.0


def facing_camera_azimuth_deg(
    facing_xy: tuple[float, float],
    facing: SourceFacing,
    *,
    view_side: ViewSide = "front",
) -> float:
    """Free-camera azimuth showing the model facing ``facing`` on screen.

    Takes the bisector of the azimuth arc satisfying both predicates: a
    three-quarter view, so the golfer reads as facing across the image while
    his front stays visible, as a broadcast camera does, rather than as a flat
    silhouette. Postcondition: :func:`assert_matches_source` accepts it.
    """
    _v.check_str(facing, "facing")
    _v.check_str(view_side, "view_side")
    key = (facing, view_side)
    if key not in _VIEW_OFFSET_DEG:
        raise ValueError(f"unsupported facing/view side pair {key!r}")
    return (facing_azimuth_deg(facing_xy) + _VIEW_OFFSET_DEG[key]) % 360.0


def assert_matches_source(
    facing_xy: tuple[float, float], azimuth_deg: float, facing: SourceFacing
) -> None:
    """Fail closed unless ``azimuth_deg`` shows the front on the requested side.

    Renderers call this in the loop, so a pose or camera change that would put
    the golfer's back to the broadcast -- the #15837 defect -- stops the run
    instead of shipping a video nobody watched frame by frame.
    """
    if not shows_face(facing_xy, azimuth_deg):
        raise ValueError(
            f"azimuth {azimuth_deg:.2f} deg shows the golfer's back, not the "
            f"front the broadcast shows"
        )
    if (observed := screen_facing(facing_xy, azimuth_deg)) != facing:
        raise ValueError(
            f"azimuth {azimuth_deg:.2f} deg faces screen {observed}, the "
            f"broadcast faces screen {facing}"
        )


def source_facing_from_forward_lean(
    head_px: tuple[float, float],
    pelvis_px: tuple[float, float],
    *,
    min_offset_px: float = 1.0,
) -> SourceFacing:
    """Broadcast facing read off the measured address forward bend.

    At address the golfer bends from the hips toward the ball, so the head sits
    horizontally ahead of the pelvis by the facing direction. Both coordinates
    come from the pinned detector observation, making the facing a measurement
    of the source rather than an assumption about the model.

    Raises:
        ValueError: the head is level with the pelvis, so the frame carries no
            horizontal facing information (a face-on or mis-detected frame).
    """
    offset = _v.check_strict_float(head_px[0], "head_px[0]") - _v.check_strict_float(
        pelvis_px[0], "pelvis_px[0]"
    )
    if abs(offset) < _v.check_nonneg_float(min_offset_px, "min_offset_px"):
        raise ValueError(
            f"address head has no horizontal offset from the pelvis "
            f"({offset:+.3f} px); the frame carries no facing information"
        )
    return "right" if offset > 0.0 else "left"
