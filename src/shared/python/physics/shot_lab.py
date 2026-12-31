"""Shot Lab fixed-golfer geometry. See docs/development/shot_lab_geometry.md."""

from dataclasses import dataclass, fields
from math import asin, cos, degrees, isfinite, radians, sin, tan

import numpy as np

from .swing_ball_flight_pipeline import SwingBallFlightPipeline, SwingState


@dataclass(frozen=True)
class Scenario:
    """Positive aim is world right. Open, strong and toe are hand-relative."""

    left: bool = False
    aim_deg: float = 0
    open_deg: float = 0
    strong_deg: float = 0
    ball_mm: float = 0
    alignment_gain: float = 0
    grip_gain: float = 0
    radius_mm: float = 1200
    plane_deg: float = 55
    closure_deg_per_m: float = 40
    speed_mps: float = 45
    loft_deg: float = 12
    attack_deg: float = 0
    clearance_mm: float = 5
    strike_toe_mm: float = 0
    strike_high_mm: float = 0
    residual_face_deg: float = 0
    residual_path_deg: float = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isfinite(value):
                raise ValueError(field.name)
        if not (
            isinstance(self.left, bool)
            and abs(self.aim_deg) <= 10
            and abs(self.open_deg) <= 10
            and abs(self.strong_deg) <= 20
            and abs(self.ball_mm) <= 75
            and 0 <= self.alignment_gain <= 1
            and 0 <= self.grip_gain <= 1
            and self.radius_mm > 75
            and 0 < self.plane_deg <= 90
            and self.speed_mps > 0
            and 0 < self.loft_deg < 90
            and abs(self.attack_deg) < 90
        ):
            raise ValueError("outside Shot Lab scenario bounds")

    @property
    def side(self) -> int:
        """Return the mirror sign, −1 for left-handed shots and +1 for right."""
        return -1 if self.left else 1


@dataclass(frozen=True)
class Delivery:
    """World right-positive horizontal angles and face-relative strike."""

    face_deg: float
    path_deg: float
    attack_deg: float
    toe_mm: float
    high_mm: float
    status: str

    @property
    def face_to_path_deg(self) -> float:
        """Return face angle minus path angle in degrees, positive to the right."""
        return self.face_deg - self.path_deg


def deliver(s: Scenario) -> Delivery:
    """Resolve the inclined arc before adding residuals. No contact clipping."""
    phase = asin(s.ball_mm / s.radius_mm)
    plane = radians(s.plane_deg)
    sag = s.radius_mm * (1 - cos(phase))
    rise = s.ball_mm * tan(radians(s.attack_deg)) + sag * sin(plane)
    toe = s.strike_toe_mm + sag * cos(plane)
    high = s.strike_high_mm - rise
    alignment = -s.open_deg * s.alignment_gain
    face = (
        alignment - s.strong_deg * s.grip_gain - s.closure_deg_per_m * s.ball_mm / 1000
    )
    path = alignment - degrees(phase) * cos(plane)
    status = "hit"
    if s.clearance_mm + rise < 0:
        status = "ground"
    elif abs(toe) > 50 or abs(high) > 25:
        status = "miss"
    return Delivery(
        s.aim_deg + s.side * (face + s.residual_face_deg),
        s.aim_deg + s.side * (path + s.residual_path_deg),
        s.attack_deg + degrees(phase) * sin(plane),
        toe,
        high,
        status,
    )


@dataclass(frozen=True)
class Flight:
    forward_m: float
    right_m: float
    apex_m: float
    start_deg: float
    launch_deg: float
    spin_rpm: float
    speed_mps: float


def _vector(right_deg: float, elevation_deg: float) -> np.ndarray:
    h, v = radians(right_deg), radians(elevation_deg)
    return np.array([cos(v) * cos(h), -cos(v) * sin(h), sin(v)])


def simulate(s: Scenario) -> Flight | None:
    """Solve locally in still air, then transform the outcome into world axes."""
    d = deliver(s)
    if d.status != "hit":
        return None
    swing = SwingState(
        clubhead_velocity=s.speed_mps * _vector(d.path_deg - s.aim_deg, d.attack_deg),
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=_vector(d.face_deg - s.aim_deg, s.loft_deg),
        clubhead_loft_deg=s.loft_deg,
        impact_offset=np.array([s.side * d.toe_mm, d.high_mm]) / 1000,
    )
    result = SwingBallFlightPipeline(flight_dt=0.02, max_flight_time=12).run(swing)
    if not result.flight_valid:
        raise ValueError(result.flight_invalid_reason)
    x, y, _ = result.trajectory[-1].position
    a = radians(s.aim_deg)
    launch = result.launch_conditions
    return Flight(
        x * cos(a) + y * sin(a),
        x * sin(a) - y * cos(a),
        result.max_height_m,
        s.aim_deg - degrees(launch.azimuth_angle),
        degrees(launch.launch_angle),
        launch.spin_rate,
        launch.velocity,
    )
