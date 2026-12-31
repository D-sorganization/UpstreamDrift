"""Optional Pinocchio reference for planar accelerations and their derivatives."""

from __future__ import annotations

from importlib import import_module

import numpy as np

from ..physics.double_pendulum import (
    DoublePendulumParameters,
    DoublePendulumState,
    PlanarHub,
)
from .matched import link_properties, solve_free, validate_inputs, validate_parameters


class PinModel:
    """A serial five-coordinate chain with prescribed x, y and hub rotation."""

    def __init__(self, parameters: DoublePendulumParameters) -> None:
        validate_parameters(parameters)
        self._pin = pin = import_module("pinocchio")
        model = pin.Model()
        model.gravity.linear = np.array([0.0, -parameters.projected_gravity, 0.0])
        origin = pin.SE3.Identity()
        x = model.addJoint(0, pin.JointModelPX(), origin, "x")
        y = model.addJoint(x, pin.JointModelPY(), origin, "y")
        parent = model.addJoint(y, pin.JointModelRZ(), origin, "beta")
        model.appendBodyToJoint(parent, pin.Inertia.Identity(), origin)
        offset = 0.0
        for name, link in (
            ("shoulder", parameters.upper_segment),
            ("wrist", parameters.lower_segment),
        ):
            mass, distance, moment = link_properties(link)
            placement = pin.SE3(np.eye(3), np.array([0.0, -offset, 0.0]))
            parent = model.addJoint(parent, pin.JointModelRZ(), placement, name)
            inertia = pin.Inertia(
                mass, np.array([0.0, -distance, 0.0]), moment * np.eye(3)
            )
            model.appendBodyToJoint(parent, inertia, origin)
            offset = link.length_m
        self._model = model
        self._data = model.createData()
        self._q, self._v, self._a = np.empty((3, 5))
        self._damping = np.diag([parameters.damping_shoulder, parameters.damping_wrist])

    def acceleration(
        self,
        state: DoublePendulumState,
        hub: PlanarHub,
        torques: tuple[float, float],
    ) -> tuple[float, float]:
        """Return finite relative accelerations (rad/s²) for two torques (N m)."""
        angles, tau = validate_inputs(state, hub, torques)
        self._q[:] = (*hub.position_m, hub.angle_rad, *angles[:2])
        self._v[:] = (*hub.velocity_m_s, hub.omega_rad_s, *angles[2:])
        self._a[:] = (*hub.acceleration_m_s2, hub.alpha_rad_s2, 0, 0)
        model, data = self._model, self._data
        bias = self._pin.rnea(model, data, self._q, self._v, self._a)
        mass = self._pin.crba(model, data, self._q)
        return solve_free(mass[3:, 3:], tau - bias[3:] - self._damping @ angles[2:])

    def linearized(
        self,
        state: DoublePendulumState,
        hub: PlanarHub,
        torques: tuple[float, float],
    ) -> tuple[tuple[float, float], np.ndarray, np.ndarray]:
        """Return acceleration, its 2×4 (q1,q2,v1,v2) Jacobian and 2×2 torque gain.

        The prescribed hub is held fixed. Differentiate the two free rows of
        RNEA(q,v,a) + D v = tau at the solved acceleration, so the q derivative
        includes the configuration dependence of the joint inertia.
        """
        acc = self.acceleration(state, hub, torques)
        self._a[3:] = acc
        dq, dv, mass = self._pin.computeRNEADerivatives(
            self._model, self._data, self._q, self._v, self._a
        )
        rhs = np.hstack((-dq[3:, 3:], -dv[3:, 3:] - self._damping, np.eye(2)))
        partials = np.linalg.solve(mass[3:, 3:], rhs)
        if not np.isfinite(partials).all():
            raise ValueError("Non-finite acceleration derivatives")
        return acc, partials[:, :4], partials[:, 4:]
