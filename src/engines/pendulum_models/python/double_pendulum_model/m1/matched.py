"""Independent MuJoCo dynamics for the prescribed-hub planar teaching model."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from src.shared.python.engine_core.mujoco_compat import (
    full_mass_matrix,
    require_strict_float64_vector,
)

from ..physics.double_pendulum import (
    MASS_MATRIX_SINGULAR_TOLERANCE,
    DoublePendulumParameters,
    DoublePendulumState,
    LowerSegmentProperties,
    PlanarHub,
    SegmentProperties,
)


def _inertial(link: SegmentProperties | LowerSegmentProperties) -> str:
    """Only the central moment around +Z enters the planar equations."""
    masses: tuple[float, ...]
    if isinstance(link, LowerSegmentProperties):
        masses = (link.shaft_mass_kg, link.clubhead_mass_kg)
        ratio = link.shaft_com_ratio
    else:
        masses = (link.mass_kg,)
        ratio = link.center_of_mass_ratio
    dimensions = require_strict_float64_vector(
        (link.length_m, ratio, *masses), "link length, COM ratio and masses"
    )
    if np.any(dimensions <= 0) or ratio > 1:
        raise ValueError("Expected positive length (m), masses (kg) and COM on link")
    mass, com, inertia = require_strict_float64_vector(
        (link.total_mass, link.center_of_mass_distance, link.inertia_about_com),
        "link mass, COM and inertia",
    )
    if inertia <= 0:
        raise ValueError("Central inertia must be positive in kg m²")
    return (
        f'<inertial mass="{mass}" pos="0 {-com} 0" '
        f'diaginertia="{inertia} {inertia} {inertia}"/>'
    )


def _model(p: DoublePendulumParameters) -> mujoco.MjModel:
    if not isinstance(p, DoublePendulumParameters) or not p.constrained_to_plane:
        raise ValueError("Expected planar double pendulum parameters")
    gravity, shoulder, wrist, _ = require_strict_float64_vector(
        (p.gravity_m_s2, p.damping_shoulder, p.damping_wrist, p.plane_inclination_deg),
        "gravity, damping and inclination",
    )
    if min(gravity, shoulder, wrist) < 0:
        raise ValueError("Expected nonnegative gravity (m/s²) and damping (N m s/rad)")
    # The carrier's unit mass and inertia affect only prescribed reaction rows.
    arm, club = p.upper_segment, p.lower_segment
    xml = f"""<mujoco>
      <compiler angle="radian"/>
      <option gravity="0 {-p.projected_gravity} 0"/>
      <worldbody>
        <body name="hub">
          <joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <joint name="beta" axis="0 0 1"/>
          <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
          <body name="arm">
            <joint name="shoulder" axis="0 0 1" damping="{shoulder}"/>
            {_inertial(arm)}
            <body name="club" pos="0 {-arm.length_m} 0">
              <joint name="wrist" axis="0 0 1" damping="{wrist}"/>
              {_inertial(club)}
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


class MatchedModel:
    """Compile an SI parameter snapshot and reuse its buffers for serial calls."""

    def __init__(self, parameters: DoublePendulumParameters) -> None:
        self._model = _model(parameters)
        self._data = mujoco.MjData(self._model)
        self._mass = np.empty((5, 5))

    def acceleration(
        self,
        state: DoublePendulumState,
        hub: PlanarHub,
        torques: tuple[float, float],
    ) -> tuple[float, float]:
        """Return finite relative accelerations (rad/s²) for two torques (N m)."""
        if not isinstance(hub, PlanarHub) or not isinstance(state, DoublePendulumState):
            raise ValueError("Expected a PlanarHub and DoublePendulumState")
        angles = require_strict_float64_vector(
            (state.theta1, state.theta2, state.omega1, state.omega2),
            "relative angles and rates",
        )
        if state.phi != 0 or state.omega_phi != 0:
            raise ValueError("Expected planar motion")
        tau = require_strict_float64_vector(
            torques, "shoulder and wrist torques", length=2
        )
        model, data = self._model, self._data
        data.qpos[:] = (*hub.position_m, hub.angle_rad, *angles[:2])
        data.qvel[:] = (*hub.velocity_m_s, hub.omega_rad_s, *angles[2:])
        # Inverse dynamics with zero joint accelerations includes prescribed
        # hub loading, velocity bias, gravity and relative hinge damping.
        data.qacc[:] = (*hub.acceleration_m_s2, hub.alpha_rad_s2, 0, 0)
        mujoco.mj_inverse(model, data)
        free = full_mass_matrix(mujoco, model, data, self._mass)[3:, 3:]
        det = np.linalg.det(free)
        if (
            not math.isfinite(det)
            or det <= MASS_MATRIX_SINGULAR_TOLERANCE
            or free[0, 0] <= 0
        ):
            raise ValueError("Expected a positive definite joint inertia")
        acc = np.linalg.solve(free, tau - data.qfrc_inverse[3:])
        if not np.isfinite(acc).all():
            raise ValueError("Non-finite joint acceleration")
        return float(acc[0]), float(acc[1])
