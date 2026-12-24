"""Closed-form reference case for the ZTCF/ZVCF weld reaction (#15685).

A hub turns about the fixed world ``y`` axis (horizontal; gravity is ``-z``).
A rigid club, carried as a free body, is welded to the hub at a grip point
off the axis. The club's principal axes are tilted against the hub axis, so
the weld must carry a gyroscopic moment as well as the centripetal force.

Coordinates (``n = 7``, ``nq = nv``)::

    q = [theta, c_x, c_y, c_z, r_x, r_y, r_z]     v = [theta_dot, c_dot, omega]

``c`` is the club's centre of mass and ``r`` its rotation vector, both in the
world frame; ``omega`` is the world angular velocity. The provider is
pointwise, like every ZTCF/ZVCF quantity. With ``I_w = R I_body R^T``::

    M = blkdiag(I_hub, m 1, I_w)        h = [0, -m g, omega x I_w omega]

so every velocity term of the club's translation enters through ``Jdot v``
and the gyroscopic term through ``h``. The closure follows the canonical
convention (``loop_nullspace/closure_convention.py``): rows ``[linear;
angular]`` of the twist of the hub ("hand") relative to the club at the grip
point, in the grip frame, so ``-lambda`` is the load on the club.

:meth:`TiltedClubOnHub.reference` is Newton-Euler for a rigid body turning
about a fixed axis. It uses neither the Jacobian, ``Jdot v`` nor any solver::

    I_yy      = I_hub + y . I_w y + m |rho_perp|^2
    alpha_d   = (rho x m g) . y / I_yy          alpha_c = tau / I_yy
    F_d       = m (alpha_d y x rho + omega^2 y x (y x rho) - g)
    N_d       = alpha_d I_w y + omega^2 y x (I_w y)
    F_c       = m alpha_c y x rho               N_c = alpha_c I_w y
    T         = N - (p - rho) x F               (free torque at the grip p)

Drift (ZTCF) keeps the rate and gravity at ``tau = 0``; control (ZVCF) is the
torque alone at rest without gravity. Units: SI. This is a software reference
for signs, frames and velocity terms, not a model of a golfer or a club.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from src.shared.python.core.physics_constants import GRAVITY_M_S2

Array = NDArray[np.float64]

__all__ = ["PartReference", "TiltedClubOnHub", "WeldReference"]

_AXIS = np.array([0.0, 1.0, 0.0])
_NV = 7


def _skew(v: Array) -> Array:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rot(rotvec: ArrayLike) -> Array:
    return np.asarray(
        Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64)).as_matrix(),
        dtype=np.float64,
    )


def _as_float_array(value: object) -> np.ndarray:
    """Raw array without coercion; rejects bool/complex/object/str dtypes."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("must be a finite numeric array") from exc
    if raw.dtype.kind not in "fiu":
        raise ValueError("must be a finite numeric array")
    return np.asarray(raw, dtype=np.float64)


def _finite_scalar(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar") from exc
    if raw.ndim != 0 or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a finite scalar")
    result = float(raw)
    if not np.isfinite(result) or (positive and result <= 0.0):
        suffix = " positive and finite" if positive else " finite"
        raise ValueError(f"{name} must be{suffix}, got {result}")
    return result


def _vector(value: ArrayLike, name: str) -> Array:
    arr = _as_float_array(value)
    if arr.shape != (_NV,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite vector of length {_NV}")
    return arr


def _vec3(value: ArrayLike, name: str) -> Array:
    arr = _as_float_array(value)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite vector of length 3")
    return arr


@dataclass(frozen=True)
class PartReference:
    """One part of the hand-on-club load: hub acceleration [rad/s^2], force [N]
    and free torque [N m] at the grip point, world frame, acting on the club."""

    alpha: float
    force_n: Array
    torque_nm: Array


@dataclass(frozen=True)
class WeldReference:
    """Closed-form drift (ZTCF) and control (ZVCF) parts at one state."""

    grip_point_m: Array
    drift: PartReference
    control: PartReference


@dataclass(frozen=True)
class TiltedClubOnHub:
    """The reference mechanism; also a ``ConstrainedEquationsOfMotionProvider``.

    ``grip_m`` and ``com_offset_m`` (grip to centre of mass) are in the hub
    frame, ``club_inertia_kg_m2`` is about the centre of mass in the club's
    principal frame, and ``tilt_rotvec`` / ``grip_frame_rotvec`` place that
    frame and the grip frame in the hub frame.

    Preconditions (``ValueError``): positive finite hub inertia, club mass and
    gravity; a symmetric positive definite club inertia; finite length-3
    vectors.
    """

    hub_inertia_kg_m2: float = 0.35
    club_mass_kg: float = 0.4
    club_inertia_kg_m2: Array = field(
        default_factory=lambda: np.diag([0.09, 0.085, 0.002])
    )
    grip_m: Array = field(default_factory=lambda: np.array([0.6, 0.1, 0.0]))
    com_offset_m: Array = field(default_factory=lambda: np.array([0.5, 0.05, 0.0]))
    tilt_rotvec: Array = field(default_factory=lambda: np.array([0.6, 0.0, 0.25]))
    grip_frame_rotvec: Array = field(default_factory=lambda: np.array([0.3, -0.5, 0.8]))
    gravity_m_s2: float = float(GRAVITY_M_S2)

    is_constrained = True
    nv = _NV

    def __post_init__(self) -> None:
        for name in ("hub_inertia_kg_m2", "club_mass_kg", "gravity_m_s2"):
            object.__setattr__(
                self, name, _finite_scalar(getattr(self, name), name, positive=True)
            )
        try:
            inertia = _as_float_array(self.club_inertia_kg_m2)
        except ValueError as exc:
            raise ValueError(
                "club_inertia_kg_m2 must be a symmetric positive definite 3 x 3"
            ) from exc
        scale = float(np.linalg.norm(inertia)) if inertia.size else 0.0
        symmetric = (
            inertia.shape == (3, 3)
            and bool(np.isfinite(inertia).all())
            and float(np.max(np.abs(inertia - inertia.T))) <= 1e-12 * max(scale, 1e-300)
            if inertia.shape == (3, 3)
            else False
        )
        if not symmetric or float(np.min(np.linalg.eigvalsh(inertia))) <= 0.0:
            raise ValueError(
                "club_inertia_kg_m2 must be a symmetric positive definite 3 x 3"
            )
        object.__setattr__(self, "club_inertia_kg_m2", inertia)
        for name in ("grip_m", "com_offset_m", "tilt_rotvec", "grip_frame_rotvec"):
            object.__setattr__(self, name, _vec3(getattr(self, name), name))

    # --- Kinematics ---------------------------------------------------------

    def com_m(self, theta: float) -> Array:
        """World position of the club's centre of mass on the closure."""
        return _rot(theta * _AXIS) @ (self.grip_m + self.com_offset_m)

    def state(self, theta: float, omega: float) -> tuple[Array, Array]:
        """Closure-consistent ``(q, v)`` at hub angle and rate; finite scalars."""
        theta = _finite_scalar(theta, "theta")
        omega = _finite_scalar(omega, "omega")
        spin = omega * _AXIS
        rho = self.com_m(theta)
        q = np.concatenate([[theta], rho, theta * _AXIS])
        return q, np.concatenate([[omega], np.cross(spin, rho), spin])

    def load(self, torque: float) -> Array:
        """Generalised load of a torque on the hub joint alone."""
        return np.concatenate([[_finite_scalar(torque, "torque")], np.zeros(_NV - 1)])

    def frame_at(self, q: ArrayLike) -> tuple[Array, Array]:
        """Canonical grip frame ``(R world<-grip, origin)`` on the hub."""
        hub = _rot(_vector(q, "q")[0] * _AXIS)
        return hub @ _rot(self.grip_frame_rotvec), hub @ self.grip_m

    def _world_inertia(self, q: Array) -> Array:
        rot = _rot(q[4:7]) @ _rot(self.tilt_rotvec)
        return np.asarray(rot @ self.club_inertia_kg_m2 @ rot.T, dtype=np.float64)

    def _weight(self) -> Array:
        return np.array([0.0, 0.0, -self.club_mass_kg * self.gravity_m_s2])

    # --- ConstrainedEquationsOfMotionProvider -------------------------------

    def mass_matrix(self, q: ArrayLike) -> Array:
        """``blkdiag(I_hub, m 1, I_w)``."""
        mass = np.zeros((_NV, _NV))
        mass[0, 0] = self.hub_inertia_kg_m2
        mass[1:4, 1:4] = self.club_mass_kg * np.eye(3)
        mass[4:, 4:] = self._world_inertia(_vector(q, "q"))
        return mass

    def bias_forces(self, q: ArrayLike, v: ArrayLike) -> Array:
        """``[0, -m g, omega x I_w omega]`` (weight and the gyroscopic moment)."""
        q_arr, omega = _vector(q, "q"), _vector(v, "v")[4:]
        gyroscopic = np.cross(omega, self._world_inertia(q_arr) @ omega)
        return np.concatenate([[0.0], -self._weight(), gyroscopic])

    def closure_jacobian(self, q: ArrayLike) -> Array:
        """Hub twist minus club twist at the grip point, grip frame, 6 x 7."""
        q_arr = _vector(q, "q")
        rot, point = self.frame_at(q_arr)
        world = np.zeros((6, _NV))
        world[:3, 0] = np.cross(_AXIS, point)
        world[3:, 0] = _AXIS
        world[:3, 1:4] = -np.eye(3)
        world[:3, 4:] = _skew(point - q_arr[1:4])
        world[3:, 4:] = -np.eye(3)
        return np.asarray(np.kron(np.eye(2), rot.T) @ world, dtype=np.float64)

    def closure_drift(self, q: ArrayLike, v: ArrayLike) -> Array:
        """``Jdot v``: the two centripetal point accelerations, grip frame.

        Exact on ``J v = 0``, where rotating the rows adds nothing.
        """
        q_arr, v_arr = _vector(q, "q"), _vector(v, "v")
        rot, point = self.frame_at(q_arr)
        spin, omega = v_arr[0] * _AXIS, v_arr[4:]
        hub = np.cross(spin, np.cross(spin, point))
        club = np.cross(omega, np.cross(omega, point - q_arr[1:4]))
        return np.concatenate([rot.T @ (hub - club), np.zeros(3)])

    # --- Independent references ---------------------------------------------

    def club_load(
        self, q: ArrayLike, v: ArrayLike, a: ArrayLike, gravity: bool
    ) -> tuple[Array, Array]:
        """Newton-Euler load the club needs: ``(force, moment about the origin)``."""
        q_arr, omega, accel = _vector(q, "q"), _vector(v, "v")[4:], _vector(a, "a")
        inertia = self._world_inertia(q_arr)
        force = self.club_mass_kg * accel[1:4] - (self._weight() if gravity else 0.0)
        moment = inertia @ accel[4:] + np.cross(omega, inertia @ omega)
        return force, moment + np.cross(q_arr[1:4], force)

    def reference(self, theta: float, omega: float, torque: float) -> WeldReference:
        """Closed-form drift and control hand-on-club loads (module docstring).

        Postcondition: the parts depend on the state only through ``theta``,
        ``omega`` and ``torque``; control is linear in ``torque`` and free of
        ``omega`` and gravity.
        """
        torque = _finite_scalar(torque, "torque")
        q, _ = self.state(theta, omega)
        rho, inertia = q[1:4], self._world_inertia(q)
        grip = self.frame_at(q)[1]
        radial = np.cross(_AXIS, np.cross(_AXIS, rho))  # -rho_perp
        total = (
            self.hub_inertia_kg_m2
            + _AXIS @ inertia @ _AXIS
            - self.club_mass_kg * (rho @ radial)
        )

        def part(alpha: float, rate: float, weight: Array) -> PartReference:
            accel = alpha * np.cross(_AXIS, rho) + rate**2 * radial
            force = self.club_mass_kg * accel - weight
            about_com = alpha * inertia @ _AXIS + rate**2 * np.cross(
                _AXIS, inertia @ _AXIS
            )
            return PartReference(
                float(alpha), force, about_com - np.cross(grip - rho, force)
            )

        alpha_drift = float(np.cross(rho, self._weight()) @ _AXIS) / total
        return WeldReference(
            grip_point_m=grip,
            drift=part(alpha_drift, omega, self._weight()),
            control=part(torque / total, 0.0, np.zeros(3)),
        )
