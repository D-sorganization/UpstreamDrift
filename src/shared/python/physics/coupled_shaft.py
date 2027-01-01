"""Flexible club driven through a rotating hub, with two-way coupling (#17890).

The hub is one rigid rotation ``theta`` with inertia ``I_h``. The shaft is clamped
to it at radius ``R`` and bends in the swing plane by ``w(x, t)``, carrying a point
head mass at its tip. With ``X = R + x`` and axial foreshortening kept to second
order, the kinetic energy is

    T = 1/2 (I + u^T S u) thetadot^2 + thetadot r^T udot + 1/2 udot^T M udot,  S = M - G

where ``r`` couples hub and shaft and ``G`` holds the centrifugal stiffening of
``N(x) = integral of mu X from x to the tip``. Lagrange's equations then return the
shaft reaction to the hub. Bending uses the lowest clamped modes of
:class:`FiniteElementShaftModel` with its stiffness and damping unchanged.

Not modelled: gravity, torsion, out-of-plane bending, head inertia and offset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.linalg import eigh

from src.shared.python.physics.flexible_shaft import (
    FiniteElementShaftModel,
    ShaftProperties,
)
from src.shared.python.physics.generalized_alpha import (
    Array,
    integrate,
    positive_real,
)


@dataclass(frozen=True)
class HubDrive:
    """Hub inertia and the pulse ``peak sin^2(pi t / duration)`` that drives it."""

    inertia_kg_m2: float
    radius_m: float
    peak_torque_nm: float
    duration_s: float

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            positive_real(getattr(self, name), name)


class ShaftResponse(NamedTuple):
    """Final head speed and the peak magnitudes over all step boundaries."""

    head_speed_mps: float
    peak_strain: float
    peak_reaction_nm: float
    max_frequency_hz: float


def _count(value: object, name: str, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 1 <= value <= upper:
        raise ValueError(f"{name} must be in [1, {upper}]")
    return value


def _shapes(s: float, length: float) -> tuple[Array, Array]:
    """Hermite deflection and slope rows at ``s`` in [0, 1] of one element."""
    deflection = [
        1 - 3 * s**2 + 2 * s**3,
        length * (s - 2 * s**2 + s**3),
        3 * s**2 - 2 * s**3,
        length * (s**3 - s**2),
    ]
    slope = [
        (6 * s**2 - 6 * s) / length,
        1 - 4 * s + 3 * s**2,
        (6 * s - 6 * s**2) / length,
        3 * s**2 - 2 * s,
    ]
    return np.array(deflection), np.array(slope)


class CoupledHubShaft:
    """Second-order system with coordinates ``[theta (rad), modal amplitudes]``."""

    def __init__(
        self,
        shaft: ShaftProperties,
        head_mass_kg: float,
        drive: HubDrive,
        n_elements: int = 8,
        n_modes: int = 3,
    ) -> None:
        """Assemble the coupling terms and keep the lowest ``n_modes`` modes."""
        head = positive_real(head_mass_kg, "head_mass_kg")
        beam = FiniteElementShaftModel(_count(n_elements, "n_elements", 200))
        dofs = 2 * n_elements
        _count(n_modes, "n_modes", dofs)
        beam.initialize(shaft)
        self.drive = drive
        self.tip_radius_m = drive.radius_m + shaft.length

        coupling, centrifugal, inertia = self._coupling(beam, head)
        mass = beam.M.copy()
        mass[-2, -2] += head
        squared, modes = eigh(beam.K, mass, subset_by_index=[0, n_modes - 1])
        self._inertia = drive.inertia_kg_m2 + inertia
        self._r = modes.T @ coupling
        self._spin = np.eye(n_modes) - modes.T @ centrifugal @ modes
        self._damping = modes.T @ beam.C @ modes
        self._stiffness = np.diag(squared)
        self._tip = modes[-2]
        self._strain = self._strain_rows(beam, shaft) @ modes

    def _coupling(
        self, beam: FiniteElementShaftModel, head: float
    ) -> tuple[Array, Array, float]:
        """Return ``r``, ``G`` and club inertia. Four Gauss points are exact."""
        points, weights = np.polynomial.legendre.leggauss(4)
        r, g = np.zeros(beam.n_dof), np.zeros((beam.n_dof, beam.n_dof))
        r[-2] = head * self.tip_radius_m
        inertia = head * self.tip_radius_m**2
        tension = head * self.tip_radius_m  # per unit squared rate, at the outer end
        for element in reversed(beam.elements):
            length, mu = element.length, element.mass_per_length
            dofs = slice(2 * element.node_i, 2 * element.node_i + 4)
            outer = self.drive.radius_m + (element.node_i + 1) * length
            for s, weight in zip((points + 1) / 2, weights * length / 2, strict=True):
                radius = outer - (1 - s) * length
                deflection, slope = _shapes(s, length)
                local = tension + mu * (outer**2 - radius**2) / 2
                r[dofs] += weight * mu * radius * deflection
                g[dofs, dofs] += weight * local * np.outer(slope, slope)
                inertia += weight * mu * radius**2
            tension += mu * (outer**2 - (outer - length) ** 2) / 2
        return r[2:], g[2:, 2:], inertia

    @staticmethod
    def _strain_rows(beam: FiniteElementShaftModel, shaft: ShaftProperties) -> Array:
        """Outer-fibre strain at both ends of every element."""
        rows = np.zeros((2 * len(beam.elements), beam.n_dof))
        for index, element in enumerate(beam.elements):
            h, first = element.length, 2 * element.node_i
            at = np.array([element.node_i, element.node_j]) * h
            fibre = (
                np.interp(at, shaft.station_positions, shaft.outer_diameter)[:, None]
                / 2
            )
            curvature = np.array(
                [[-6 / h, -4, 6 / h, -2], [6 / h, 2, -6 / h, 4]], dtype=float
            )
            rows[2 * index : 2 * index + 2, first : first + 4] = fibre * curvature / h
        return rows[:, 2:]

    def torque(self, t: float) -> float:
        """Applied hub torque in N m."""
        phase = math.pi * t / self.drive.duration_s
        return self.drive.peak_torque_nm * math.sin(phase) ** 2

    def mass(self, q: Array) -> Array:
        """Coupled mass matrix at the current bend."""
        matrix = np.eye(q.size)
        matrix[0, 0] = self._inertia + q[1:] @ self._spin @ q[1:]
        matrix[0, 1:] = matrix[1:, 0] = self._r
        return matrix

    def force(self, t: float, q: Array, v: Array) -> Array:
        """Torque, elastic and damping forces, and rotation-rate terms."""
        rate, bend, bend_rate = v[0], q[1:], v[1:]
        spun = self._spin @ bend
        out = np.empty(q.size)
        out[0] = self.torque(t) - 2 * rate * (bend_rate @ spun)
        out[1:] = rate**2 * spun - self._damping @ bend_rate - self._stiffness @ bend
        return out

    def tangents(self, q: Array, v: Array) -> tuple[Array, Array]:
        """Exact negative derivatives of :meth:`force` by rate and position."""
        rate, spun, spun_rate = v[0], self._spin @ q[1:], self._spin @ v[1:]
        damping, stiffness = np.zeros((2, q.size, q.size))
        damping[0, 0] = 2 * (v[1:] @ spun)
        damping[0, 1:] = 2 * rate * spun
        damping[1:, 0] = -2 * rate * spun
        damping[1:, 1:] = self._damping
        stiffness[0, 1:] = 2 * rate * spun_rate
        stiffness[1:, 1:] = self._stiffness - rate**2 * self._spin
        return damping, stiffness

    def max_frequency_hz(self, hub_rate_rad_s: float) -> float:
        """Highest coupled frequency about a straight shaft at a fixed hub rate."""
        rest = np.zeros(self._r.size + 1)
        rate = rest.copy()
        rate[0] = hub_rate_rad_s
        _, stiffness = self.tangents(rest, rate)
        squared = eigh(stiffness, self.mass(rest), eigvals_only=True)
        return float(math.sqrt(squared[-1]) / (2 * math.pi))

    def solve(self, step_s: float) -> ShaftResponse:
        """Drive the club from rest for the whole pulse."""
        rest = np.zeros(self._r.size + 1)
        run = integrate(self, rest, rest, self.drive.duration_s, step_s)
        bend, rate = run.q[:, 1:], run.v[:, 0]
        tip, tip_rate = bend[-1] @ self._tip, run.v[-1, 1:] @ self._tip
        applied = np.array([self.torque(t) for t in run.time_s])
        reaction = applied - self.drive.inertia_kg_m2 * run.a[:, 0]
        return ShaftResponse(
            math.hypot(tip_rate + self.tip_radius_m * rate[-1], tip * rate[-1]),
            float(np.max(np.abs(bend @ self._strain.T))),
            float(np.max(np.abs(reaction))),
            self.max_frequency_hz(float(np.max(np.abs(rate)))),
        )
