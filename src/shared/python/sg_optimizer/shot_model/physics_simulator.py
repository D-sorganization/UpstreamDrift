"""Impact conditions -> landing offsets via the repo's swing/ball-flight pipeline.

Adapter for the dispersion tables (#14567, #14610): it maps one row of ``IMPACT_FIELDS``
(GCV-15 signs: +face open, +path in-to-out, +attack angle up; speed in mph,
angles in degrees, strike offsets in mm) to a ``SwingState`` and runs
``SwingBallFlightPipeline``. Frame: x downrange, y left, z up; results are
yards (``along`` = x, ``lateral`` = y, so an open face lands at negative y).

ASSUMPTION: club loft per skill is a typical value (``CLUB_LOFT_DEG``) and head
mass / MOI use the ``SwingState`` defaults; both are placeholders until a fit
(B7) or a club-spec source supplies them.
"""

from __future__ import annotations

import functools
import logging

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure, require
from src.shared.python.physics.ball_flight_validity import (
    club_class_of,
    ends_on_ground,
)
from src.shared.python.physics.ball_launch_conditions import EnvironmentalConditions
from src.shared.python.physics.swing_ball_flight_pipeline import (
    PipelineResult,
    SwingBallFlightPipeline,
    SwingState,
)
from src.shared.python.sg_optimizer.shot_model.ground_runout import (
    landing_backspin_rads,
)
from src.shared.python.sg_optimizer.shot_model.skill_family import (
    IMPACT_FIELDS,
    SKILL_NAMES,
)

logger = logging.getLogger(__name__)
MPH_TO_MS = 0.44704
M_TO_YD = 1.0 / 0.9144
CLUB_LOFT_DEG: dict[str, float] = {
    "driver": 10.5,
    "fairway_wood": 15.0,
    "long_iron": 21.0,
    "mid_iron": 28.0,
    "short_iron": 38.0,
    "wedge": 50.0,
    "pitch": 54.0,
    "chip": 56.0,
    "bunker": 56.0,
}
# A representative bag club per skill, within a few degrees of ``CLUB_LOFT_DEG``. The
# short-game shots have no bag club of their own and keep the shot name.
REPRESENTATIVE_CLUB: dict[str, str] = {
    "driver": "driver",
    "fairway_wood": "3_wood",
    "long_iron": "4_iron",
    "mid_iron": "6_iron",
    "short_iron": "8_iron",
    "wedge": "gw",
    "pitch": "pitch",
    "chip": "chip",
    "bunker": "bunker",
}


@functools.cache
def pipeline_club(skill: str) -> str:
    """Club name handed to ``SwingBallFlightPipeline.run`` for ``skill`` (#15443).

    The club's class sets the launch-spin cap. A club no class pattern matches
    (the short-game shots, which keep the shot name) gets the pipeline's own
    fallback, the driver envelope, as ``launch_spin_envelope`` documents; that
    fallback is logged once per skill rather than taken silently.
    """
    require(skill in SKILL_NAMES, f"unknown skill {skill!r}")
    club = REPRESENTATIVE_CLUB[skill]
    if club_class_of(club) is None:
        logger.warning(
            "skill %r: club %r matches no launch-spin class; the pipeline uses "
            "the fallback (driver) spin envelope",
            skill,
            club,
        )
    return club


def swing_state_from_impact(impact: NDArray[np.float64], skill: str) -> SwingState:
    """One impact-condition row -> clubhead kinematics at impact."""
    require(skill in SKILL_NAMES, f"unknown skill {skill!r}")
    require(len(impact) == len(IMPACT_FIELDS), f"need {len(IMPACT_FIELDS)} values")
    speed, face, path, aoa, toe, high = (float(v) for v in impact)
    require(speed > 0, "clubhead speed must be > 0", speed)
    p, a, f = np.radians([path, aoa, face])
    direction = np.array(
        [np.cos(a) * np.cos(p), -np.cos(a) * np.sin(p), np.sin(a)], dtype=float
    )
    loft = np.radians(CLUB_LOFT_DEG[skill])
    normal = np.array(
        [np.cos(loft) * np.cos(f), -np.cos(loft) * np.sin(f), np.sin(loft)]
    )
    return SwingState(
        clubhead_velocity=direction * speed * MPH_TO_MS,
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=normal,
        clubhead_loft_deg=CLUB_LOFT_DEG[skill],
        impact_offset=np.array([toe, high]) / 1000.0,
        engine_name="sg_optimizer",
    )


def _landing_backspin(result: PipelineResult, velocity: NDArray[np.float64]) -> float:
    """Decayed launch spin about the backspin axis ``u x z`` of the landing direction."""
    launch = result.launch_conditions
    h = float(np.hypot(velocity[0], velocity[1]))
    back = np.array([velocity[1], -velocity[0], 0.0]) / h if h > 0.0 else np.zeros(3)
    share = float(np.dot(launch.spin_axis, back) / np.linalg.norm(launch.spin_axis))
    return landing_backspin_rads(launch.spin_rate, result.flight_time_s, share)


class PipelineLandingSimulator:
    """``LandingSimulator`` over ``SwingBallFlightPipeline`` (one pipeline per wind).

    ``landing_state=True`` returns ``(n, 6)`` rows ``(x_yd, y_yd, vx, vy, vz m/s,
    backspin rad/s)`` at first ground contact, the input of ``ground_runout`` (B3b);
    the default is carry ``(n, 2)``.
    """

    def __init__(self, *, landing_state: bool = False) -> None:
        self._landing_state = landing_state
        self._pipelines: dict[tuple[float, float], SwingBallFlightPipeline] = {}

    def _pipeline(self, wind: tuple[float, float]) -> SwingBallFlightPipeline:
        if wind not in self._pipelines:
            head, cross = wind  # mph; headwind blows toward -x, crosswind toward +y
            env = EnvironmentalConditions(
                wind_velocity=np.array([-head, cross, 0.0]) * MPH_TO_MS
            )
            self._pipelines[wind] = SwingBallFlightPipeline(environment=env)
        return self._pipelines[wind]

    def __call__(
        self,
        impacts: NDArray[np.float64],
        skill: str,
        wind: tuple[float, float],
        slope: str = "flat",
        lie: str = "fairway",
        spin_factor: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Land each impact row; ``spin_factor`` scales row i's launch spin; ``slope``/``lie`` match :data:`LandingSimulator` and are ignored here.

        Raises:
            ValueError: a ball is still in the air at the pipeline's flight time
                limit, so it has no landing point (#15443).
        """
        _ = (slope, lie)
        n = len(impacts)
        spin = np.ones(n) if spin_factor is None else np.asarray(spin_factor, float)
        require(spin.shape == (n,), "spin_factor must have one entry per impact row")
        pipe, club = self._pipeline(wind), pipeline_club(skill)
        out = np.empty((n, 6 if self._landing_state else 2))
        for i in range(n):
            swing = swing_state_from_impact(impacts[i], skill)
            result = pipe.run(swing, spin_factor=float(spin[i]), club=club)
            end = result.trajectory[-1]
            # Only the landing matters here: a landed flight outside the reporting
            # envelope (blown back, far off line) still has a landing point.
            if not ends_on_ground(np.array([end.position], dtype=float)):
                raise ValueError(
                    f"{skill} flight of impact row {i} (wind {wind} mph) ends at "
                    f"{end.time:.1f} s before landing; it has no landing point"
                )
            out[i, :2] = (end.position[0] * M_TO_YD, end.position[1] * M_TO_YD)
            if self._landing_state:
                out[i, 2:5] = end.velocity[:3]
                out[i, 5] = _landing_backspin(result, end.velocity[:3])
        ensure(bool(np.isfinite(out).all()), "pipeline produced non-finite landing")
        return out
