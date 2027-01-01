"""Independent MuJoCo reference for the prescribed-hub two-link M1 (#18196 WP3a).

**Inertia unqualified.** The fixture compiles an identical planar two-link
chain with a prescribed translating, rotating hub. It checks the algebra of
the M1 equations on matching links only; it says nothing about a golfer or
the accuracy of a reduced model. MuJoCo is imported on demand so this stays
an optional dependency.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.shared.python.engine_core.mujoco_compat import (
    full_mass_matrix,
    require_strict_float64_vector,
)

from .physics import (
    DoublePendulumParameters,
    DoublePendulumState,
    LowerSegmentProperties,
    PlanarHub,
    SegmentProperties,
)
from .physics.double_pendulum import MASS_MATRIX_SINGULAR_TOLERANCE

__all__ = [
    "ACCELERATION_ATOL",
    "ACCELERATION_RTOL",
    "MatchedModel",
    "accelerations_agree",
    "link_properties",
    "solve_free",
]

# Per-joint acceptance band in rad/s²: |M1 - MuJoCo| <= atol + rtol * |MuJoCo|.
ACCELERATION_RTOL = 1e-8
ACCELERATION_ATOL = 1e-10

_CARRIER_INERTIA = 1.0  # unit carrier mass and inertia affect only reaction rows


def _require_mujoco() -> Any:
    """Import MuJoCo on demand; raise ImportError when the extra is absent."""
    try:
        import mujoco
    except ImportError as exc:
        raise ImportError(
            "MuJoCo is required for the matched two-link fixture"
        ) from exc
    return mujoco


def link_properties(
    link: SegmentProperties | LowerSegmentProperties,
) -> tuple[float, float, float]:
    """Return total mass (kg), COM distance (m) and central inertia (kg m²).

    Preconditions: a known segment type with positive length, positive
    component masses, COM ratios in (0, 1], a COM on the link and a positive
    central inertia. Raises ValueError otherwise.
    """
    ratios: tuple[float, ...]
    masses: tuple[float, ...]
    if isinstance(link, LowerSegmentProperties):
        ratios = (link.shaft_com_ratio,)
        masses = (link.shaft_mass_kg, link.clubhead_mass_kg)
    elif isinstance(link, SegmentProperties):
        ratios = (link.center_of_mass_ratio,)
        masses = (link.mass_kg,)
    else:
        raise ValueError("Expected pendulum segment properties")
    length = float(require_strict_float64_vector((link.length_m,), "link length")[0])
    ratios_v = require_strict_float64_vector(ratios, "link COM ratio")
    masses_v = require_strict_float64_vector(masses, "link masses")
    if length <= 0 or np.any(masses_v <= 0):
        raise ValueError("Expected positive length (m) and component masses (kg)")
    if np.any(ratios_v <= 0) or np.any(ratios_v > 1):
        raise ValueError("Expected COM ratios in (0, 1] along the link")
    com = float(
        require_strict_float64_vector(
            (link.center_of_mass_distance,), "link COM distance"
        )[0]
    )
    inertia = float(
        require_strict_float64_vector((link.inertia_about_com,), "central inertia")[0]
    )
    if com <= 0 or com > length:
        raise ValueError("Expected COM on the link, in (0, length]")
    if inertia <= 0:
        raise ValueError("Central inertia must be positive in kg m²")
    return float(np.sum(masses_v)), com, inertia


def validate_parameters(parameters: DoublePendulumParameters) -> None:
    """Require planar parameters with finite, nonnegative SI constants."""
    if not isinstance(parameters, DoublePendulumParameters):
        raise ValueError("Expected DoublePendulumParameters")
    if not parameters.constrained_to_plane:
        raise ValueError("Expected planar double pendulum parameters")
    gravity, shoulder, wrist, _ = require_strict_float64_vector(
        (
            parameters.gravity_m_s2,
            parameters.damping_shoulder,
            parameters.damping_wrist,
            parameters.plane_inclination_deg,
        ),
        "gravity, damping and inclination",
    )
    if min(gravity, shoulder, wrist) < 0:
        raise ValueError("Expected nonnegative gravity (m/s²) and damping (N m s/rad)")
    link_properties(parameters.upper_segment)
    link_properties(parameters.lower_segment)


def _inertial(link: SegmentProperties | LowerSegmentProperties) -> str:
    """Describe a link about its hinge; only the central Z moment enters."""
    mass, com, inertia = link_properties(link)
    return (
        f'<inertial mass="{mass}" pos="0 {-com} 0" '
        f'diaginertia="{inertia} {inertia} {inertia}"/>'
    )


def _model_xml(parameters: DoublePendulumParameters) -> str:
    """Build the identical two-link chain: two hub slides, a hub hinge, two links."""
    validate_parameters(parameters)
    arm = parameters.upper_segment
    return f"""<mujoco>
      <compiler angle="radian"/>
      <option gravity="0 {-parameters.projected_gravity} 0"/>
      <worldbody>
        <body name="hub">
          <joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <joint name="beta" type="hinge" axis="0 0 1"/>
          <inertial mass="{_CARRIER_INERTIA}" pos="0 0 0" diaginertia="1 1 1"/>
          <body name="arm">
            <joint name="shoulder" type="hinge" axis="0 0 1" damping="{parameters.damping_shoulder}"/>
            {_inertial(arm)}
            <body name="club" pos="0 {-float(arm.length_m)} 0">
              <joint name="wrist" type="hinge" axis="0 0 1" damping="{parameters.damping_wrist}"/>
              {_inertial(parameters.lower_segment)}
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>"""


def _validate_inputs(
    state: DoublePendulumState, hub: PlanarHub, torques: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return four finite planar state values and two torques (N m)."""
    if not isinstance(state, DoublePendulumState) or not isinstance(hub, PlanarHub):
        raise ValueError("Expected a DoublePendulumState and a PlanarHub")
    if state.phi != 0 or state.omega_phi != 0:
        raise ValueError("Expected planar motion in the swing plane")
    values = require_strict_float64_vector(
        (state.theta1, state.theta2, state.omega1, state.omega2),
        "relative angles and rates",
    )
    tau = require_strict_float64_vector(torques, "shoulder and wrist torques", length=2)
    return values, tau


def solve_free(free: np.ndarray, rhs: np.ndarray) -> tuple[float, float]:
    """Solve M q'' = rhs (rad/s²) for the two free joint rows.

    Preconditions: a finite, symmetric 2x2 joint inertia and a finite
    length-two right-hand side. Raises TypeError for bool, complex,
    non-numeric or non-array input and ValueError unless the inertia is
    symmetric (within a norm-scaled tolerance), positive definite above the
    engine's singularity threshold, and yields finite accelerations.
    """
    if not isinstance(free, np.ndarray) or not isinstance(rhs, np.ndarray):
        raise TypeError("Expected ndarray joint inertia and right-hand side")
    if free.shape != (2, 2) or rhs.shape != (2,):
        raise ValueError("Expected a two-joint system")
    inertia = require_strict_float64_vector(
        free.reshape(-1), "joint inertia", length=4
    ).reshape(2, 2)
    loads = require_strict_float64_vector(rhs, "joint loads", length=2)
    scale = max(1.0, float(np.linalg.norm(inertia)))
    if float(np.max(np.abs(inertia - inertia.T))) > 1e-12 * scale:
        raise ValueError("Expected a symmetric joint inertia")
    determinant = float(inertia[0, 0] * inertia[1, 1] - inertia[0, 1] * inertia[1, 0])
    if (
        not math.isfinite(determinant)
        or determinant <= MASS_MATRIX_SINGULAR_TOLERANCE
        or inertia[0, 0] <= 0
    ):
        raise ValueError("Expected a positive definite joint inertia")
    acceleration = np.linalg.solve(inertia, loads)
    if not np.all(np.isfinite(acceleration)):
        raise ValueError("Non-finite joint acceleration")
    return float(acceleration[0]), float(acceleration[1])


def accelerations_agree(
    actual: tuple[float, float],
    expected: tuple[float, float],
    *,
    rtol: float = ACCELERATION_RTOL,
    atol: float = ACCELERATION_ATOL,
) -> bool:
    """Return True when |actual - expected| <= atol + rtol |expected| per joint.

    Preconditions: two finite accelerations (rad/s²) and finite nonnegative
    tolerances. Raises ValueError or TypeError otherwise.
    """
    left = require_strict_float64_vector(actual, "M1 accelerations", length=2)
    right = require_strict_float64_vector(expected, "MuJoCo accelerations", length=2)
    limits = require_strict_float64_vector((rtol, atol), "acceleration tolerances")
    if np.any(limits < 0):
        raise ValueError("Tolerances must be finite and nonnegative")
    rtol_value, atol_value = float(limits[0]), float(limits[1])
    return bool(np.all(np.abs(left - right) <= atol_value + rtol_value * np.abs(right)))


class MatchedModel:
    """Compiled MuJoCo two-link chain carrying the prescribed M1 hub."""

    def __init__(self, parameters: DoublePendulumParameters) -> None:
        """Compile identical links and reuse buffers across evaluations."""
        mujoco = _require_mujoco()
        self._mujoco = mujoco
        self._model = mujoco.MjModel.from_xml_string(_model_xml(parameters))
        self._data = mujoco.MjData(self._model)
        self._mass = np.empty((self._model.nv, self._model.nv))

    def acceleration(
        self,
        state: DoublePendulumState,
        hub: PlanarHub,
        torques: tuple[float, float],
    ) -> tuple[float, float]:
        """Return relative joint accelerations (rad/s²) for the given loads.

        Preconditions: a planar state, a PlanarHub and finite shoulder and
        wrist torques in N m. Raises ValueError or TypeError for invalid input.
        """
        values, tau = _validate_inputs(state, hub, torques)
        model, data = self._model, self._data
        data.qpos[:] = (*hub.position_m, hub.angle_rad, values[0], values[1])
        data.qvel[:] = (*hub.velocity_m_s, hub.omega_rad_s, values[2], values[3])
        # Zero joint accelerations make inverse dynamics report every load on
        # the two hinges: prescribed hub inertia, gravity, velocity bias, damping.
        data.qacc[:] = (*hub.acceleration_m_s2, hub.alpha_rad_s2, 0.0, 0.0)
        self._mujoco.mj_inverse(model, data)
        free = full_mass_matrix(self._mujoco, model, data, self._mass)[3:, 3:]
        return solve_free(free, tau - data.qfrc_inverse[3:])
