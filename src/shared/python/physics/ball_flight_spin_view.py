"""Ball-flight spin-axis view and illustrative impact compression (#18320).

One headless core shared by the REST API, MCP tools, the ``ud-sim`` CLI, the
PyQt Shot Tracer and the React ball-flight screen (issue #18328). The frame
convention is the flight models' UD-07 frame
(``UnifiedLaunchConditions.get_spin_vector``): x downrange, y left, z up.
Positive ``spin_axis_tilt_deg`` adds sidespin about +Z and curves the ball
toward +Y (left, draw/hook); negative tilt curves it right (fade/slice).

Compression is illustrative: no validated contact model in this repository
supplies deformation or contact time, so every impact frame carries
``illustrative=True``. All public functions are pure and validate inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

Vec3 = tuple[float, float, float]
CurveDirection = Literal["left", "right", "straight"]

#: Version of the request/result payload shared across every client surface.
SPIN_VIEW_SCHEMA_VERSION = "1.0.0"

#: On-screen spin runs at 1/SPIN_SLOWDOWN_FACTOR of the real rate so it reads.
SPIN_SLOWDOWN_FACTOR = 60.0
#: |tilt| (deg) at or below this reads as pure backspin.
STRAIGHT_TILT_EPSILON_DEG = 0.05
#: |lateral| (m) at or below this reads as a straight flight.
STRAIGHT_LATERAL_EPSILON_M = 0.05

#: Schematic impact-cycle geometry (SVG units) and timing (seconds).
IMPACT_BALL_R = 20.0
GROUND_Y = 122.0
CONTACT_X = 135.0
CLUB_REST_X = 250.0
APPROACH_END = 0.32
CONTACT_END = 0.5
LAUNCH_END = 0.92
#: Contact-cycle position of the static frame shown under reduced motion.
STATIC_IMPACT_POS = (APPROACH_END + CONTACT_END) / 2.0
#: Peak radial compression fraction of the ball (schematic, illustrative).
ILLUSTRATIVE_COMPRESSION_FRACTION = 0.28
#: Duration of one schematic impact cycle on screen, seconds.
IMPACT_CYCLE_S = 2.6

IMPACT_PHASE_LABELS: Mapping[str, str] = {
    "approach": "Approach",
    "contact": "Contact — ball compressed",
    "launch": "Launch",
    "settle": "Reset",
}

CURVE_DIRECTION_LABELS: Mapping[CurveDirection, str] = {
    "left": "Draw / hook — curves left",
    "right": "Fade / slice — curves right",
    "straight": "Straight — pure backspin",
}

_DEG = math.pi / 180.0

#: Deterministic synthetic dimple seeds plus one marker that makes spin legible.
DIMPLES: tuple[Vec3, ...] = tuple(
    (
        math.sqrt(max(0.0, 1.0 - z * z))
        * math.cos(math.pi * (3.0 - math.sqrt(5.0)) * i),
        math.sqrt(max(0.0, 1.0 - z * z))
        * math.sin(math.pi * (3.0 - math.sqrt(5.0)) * i),
        z,
    )
    for i in range(46)
    for z in (1.0 - (2 * i + 1) / 46.0,)
)
LOGO: Vec3 = (0.0, 0.0, 1.0)


def _finite(value: object, name: str) -> float:
    """Require a finite real number (bools rejected); return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {value!r}")
    return number


def _axis_tilt(axis_tilt_deg: object) -> float:
    """Require a finite spin-axis tilt within the flight-model range."""
    tilt = _finite(axis_tilt_deg, "spin_axis_tilt_deg")
    if abs(tilt) > 90.0:
        raise ValueError(f"spin_axis_tilt_deg must be within [-90, 90]; got {tilt}")
    return tilt


def impact_contract() -> dict[str, Any]:
    """The illustrative impact-cycle contract shared with every renderer."""
    return {
        "illustrative": True,
        "cycle_s": IMPACT_CYCLE_S,
        "static_pos": STATIC_IMPACT_POS,
        "approach_end": APPROACH_END,
        "contact_end": CONTACT_END,
        "launch_end": LAUNCH_END,
        "compression_fraction": ILLUSTRATIVE_COMPRESSION_FRACTION,
        "phase_labels": dict(IMPACT_PHASE_LABELS),
    }


def curve_direction_from_tilt(axis_tilt_deg: float) -> CurveDirection:
    """Curve direction of the flight models: +tilt curves left (UD-07)."""
    tilt = _axis_tilt(axis_tilt_deg)
    if abs(tilt) <= STRAIGHT_TILT_EPSILON_DEG:
        return "straight"
    return "left" if tilt > 0.0 else "right"


def curve_direction_for_flight(
    axis_tilt_deg: float, drawn_lateral_m: float | None = None
) -> CurveDirection:
    """Curve direction of the drawn flight (+Y is left); falls back to tilt."""
    tilt_direction = curve_direction_from_tilt(axis_tilt_deg)
    if drawn_lateral_m is None:
        return tilt_direction
    lateral = _finite(drawn_lateral_m, "drawn_lateral_deviation_m")
    if abs(lateral) <= STRAIGHT_LATERAL_EPSILON_M:
        return "straight"
    return "left" if lateral > 0.0 else "right"


def curve_direction_label(direction: str) -> str:
    """Human-readable curve direction label."""
    if direction not in CURVE_DIRECTION_LABELS:
        raise ValueError(f"Unknown curve direction: {direction!r}")
    return CURVE_DIRECTION_LABELS[direction]  # type: ignore[index]


def spin_axis_unit(axis_tilt_deg: float) -> Vec3:
    """Unit angular-velocity axis of the ball in the flight frame (azimuth 0)."""
    angle = _axis_tilt(axis_tilt_deg) * _DEG
    return (0.0, -math.cos(angle), math.sin(angle))


def build_spin_readout(
    spin_rate_rpm: float,
    axis_tilt_deg: float,
    drawn_lateral_m: float | None = None,
    *,
    slowdown_factor: float = SPIN_SLOWDOWN_FACTOR,
) -> dict[str, Any]:
    """Versioned spin readout shown beside the drawn flight (#18320)."""
    spin_rate = _finite(spin_rate_rpm, "spin_rate_rpm")
    if spin_rate < 0.0:
        raise ValueError(f"spin_rate_rpm must be >= 0; got {spin_rate}")
    tilt = _axis_tilt(axis_tilt_deg)
    factor = _finite(slowdown_factor, "slowdown_factor")
    if factor <= 0.0:
        raise ValueError(f"slowdown_factor must be > 0; got {factor}")
    direction = curve_direction_for_flight(tilt, drawn_lateral_m)
    display_rev_per_sec = spin_rate / 60.0 / factor
    return {
        "schema_version": SPIN_VIEW_SCHEMA_VERSION,
        "spin_rate_rpm": spin_rate,
        "axis_tilt_deg": tilt,
        "spin_axis_unit": list(spin_axis_unit(tilt)),
        "display_rev_per_sec": display_rev_per_sec,
        "display_period_s": (
            1.0 / display_rev_per_sec if display_rev_per_sec > 0.0 else None
        ),
        "slowdown_factor": factor,
        "curve_direction": direction,
        "curve_label": curve_direction_label(direction),
    }


def rotate_about_axis(point: Sequence[float], axis: Vec3, angle_rad: float) -> Vec3:
    """Right-hand Rodrigues rotation of ``point`` about a unit ``axis``."""
    px, py, pz = (float(value) for value in point)
    ax, ay, az = axis
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    dot = ax * px + ay * py + az * pz
    cross_x = ay * pz - az * py
    cross_y = az * px - ax * pz
    cross_z = ax * py - ay * px
    blend = 1.0 - cos_a
    return (
        px * cos_a + cross_x * sin_a + ax * dot * blend,
        py * cos_a + cross_y * sin_a + ay * dot * blend,
        pz * cos_a + cross_z * sin_a + az * dot * blend,
    )


def project_ball_points(
    points: Sequence[Sequence[float]], axis: Vec3, angle_rad: float
) -> list[dict[str, float]]:
    """Orthographic projection of the near hemisphere (viewer behind ball)."""
    projected: list[dict[str, float]] = []
    for point in points:
        qx, qy, qz = rotate_about_axis(point, axis, angle_rad)
        if qx <= 0.05:
            nearness = (1.0 - qx) / 2.0
            projected.append(
                {
                    "x": -qy,
                    "y": qz,
                    "depth": -qx,
                    "scale": 0.55 + 0.45 * nearness,
                    "opacity": 0.25 + 0.65 * nearness,
                }
            )
    projected.sort(key=lambda item: item["depth"])
    return projected


def ball_frame(axis_tilt_deg: float, spin_angle_rad: float = 0.0) -> dict[str, Any]:
    """Projected near-hemisphere ball rotated about its tilted spin axis."""
    tilt = _axis_tilt(axis_tilt_deg)
    angle = _finite(spin_angle_rad, "spin_angle_rad")
    axis = spin_axis_unit(tilt)
    logo = project_ball_points((LOGO,), axis, angle)
    return {
        "axis_tilt_deg": tilt,
        "spin_angle_rad": angle,
        "axis_unit": list(axis),
        "dimples": project_ball_points(DIMPLES, axis, angle),
        "logo": logo[0] if logo else None,
    }


def impact_frame_at(cycle_pos: float) -> dict[str, Any]:
    """One schematic frame of the illustrative impact cycle (SVG units)."""
    pos = _finite(cycle_pos, "cycle_pos") % 1.0
    rest: dict[str, Any] = {
        "compression": 0.0,
        "face_x": CONTACT_X,
        "ball_cx": CONTACT_X - IMPACT_BALL_R,
        "ball_cy": GROUND_Y - IMPACT_BALL_R,
        "ball_rx": IMPACT_BALL_R,
        "ball_ry": IMPACT_BALL_R,
        "ball_opacity": 1.0,
    }
    if pos < APPROACH_END:
        u = pos / APPROACH_END
        rest.update(
            phase="approach",
            progress=u,
            face_x=CLUB_REST_X - (CLUB_REST_X - CONTACT_X) * (1.0 - (1.0 - u) ** 2),
        )
    elif pos < CONTACT_END:
        u = (pos - APPROACH_END) / (CONTACT_END - APPROACH_END)
        compression = math.sin(math.pi * u)
        shrink = 1.0 - ILLUSTRATIVE_COMPRESSION_FRACTION * compression
        ball_rx = IMPACT_BALL_R * shrink
        ball_ry = IMPACT_BALL_R / shrink
        rest.update(
            phase="contact",
            progress=u,
            compression=compression,
            face_x=CONTACT_X,
            ball_cx=CONTACT_X - ball_rx,
            ball_cy=GROUND_Y - ball_ry,
            ball_rx=ball_rx,
            ball_ry=ball_ry,
        )
    elif pos < LAUNCH_END:
        u = (pos - CONTACT_END) / (LAUNCH_END - CONTACT_END)
        distance = 170.0 * u
        rest.update(
            phase="launch",
            progress=u,
            ball_cx=(CONTACT_X - IMPACT_BALL_R) - math.cos(22.0 * _DEG) * distance,
            ball_cy=(GROUND_Y - IMPACT_BALL_R) - math.sin(22.0 * _DEG) * distance,
            ball_opacity=max(0.0, 1.0 - (u - 0.7) / 0.3) if u > 0.7 else 1.0,
        )
    else:
        rest.update(
            phase="settle",
            progress=(pos - LAUNCH_END) / (1.0 - LAUNCH_END),
            face_x=CLUB_REST_X,
            ball_opacity=0.0,
        )
    phase = str(rest["phase"])
    rest["phase_label"] = IMPACT_PHASE_LABELS[phase]
    rest["illustrative"] = True
    rest["cycle_s"] = IMPACT_CYCLE_S
    return rest


def spin_view(
    spin_rate_rpm: float,
    axis_tilt_deg: float,
    drawn_lateral_m: float | None = None,
    *,
    spin_angle_rad: float = 0.0,
    cycle_pos: float = STATIC_IMPACT_POS,
    slowdown_factor: float = SPIN_SLOWDOWN_FACTOR,
) -> dict[str, Any]:
    """Full versioned spin-view payload shared by API, MCP, CLI and GUIs."""
    readout = build_spin_readout(
        spin_rate_rpm,
        axis_tilt_deg,
        drawn_lateral_m,
        slowdown_factor=slowdown_factor,
    )
    return {
        "schema_version": SPIN_VIEW_SCHEMA_VERSION,
        "spin_readout": readout,
        "spin_axis_unit": list(readout["spin_axis_unit"]),
        "ball_frame": ball_frame(axis_tilt_deg, spin_angle_rad),
        "impact_frame": impact_frame_at(cycle_pos),
        "impact_contract": impact_contract(),
    }


__all__ = [
    "APPROACH_END",
    "CONTACT_END",
    "CURVE_DIRECTION_LABELS",
    "CONTACT_X",
    "CLUB_REST_X",
    "DIMPLES",
    "GROUND_Y",
    "ILLUSTRATIVE_COMPRESSION_FRACTION",
    "IMPACT_BALL_R",
    "IMPACT_CYCLE_S",
    "IMPACT_PHASE_LABELS",
    "LAUNCH_END",
    "LOGO",
    "SPIN_SLOWDOWN_FACTOR",
    "SPIN_VIEW_SCHEMA_VERSION",
    "STATIC_IMPACT_POS",
    "STRAIGHT_LATERAL_EPSILON_M",
    "STRAIGHT_TILT_EPSILON_DEG",
    "ball_frame",
    "build_spin_readout",
    "curve_direction_for_flight",
    "curve_direction_from_tilt",
    "curve_direction_label",
    "impact_contract",
    "impact_frame_at",
    "project_ball_points",
    "rotate_about_axis",
    "spin_axis_unit",
    "spin_view",
]
