"""Native flexible golfer with a compliant closing hand and explicit ground (#17954)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.engines.physics_engines.mujoco.python.grip_bushing import site_state
from src.shared.python.grip_contact import (
    BushingParameters,
    BushingWrench,
    bushing_wrench,
)
from src.shared.python.motion_matching.contact_law import ContactSample
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

Array = NDArray[np.float64]
DT = 0.00025


def total_normal_force(samples: Mapping[str, ContactSample]) -> float:
    """Sum support magnitudes in N, including surfaces with distinct normals."""
    return sum(float(np.linalg.norm(s.normal_force_n)) for s in samples.values())


@dataclass(frozen=True)
class ContactStep:
    """World SI vectors. Momentum and impulse use linear then angular about world zero."""

    time_s: float
    before: Array
    after: Array
    impulse: Array
    ground_n: Array
    grip: BushingWrench
    stiffer: BushingWrench
    contact_steps: float
    penetration_m: float
    lift_m: float
    work_j: float
    normal_force_n: float


@dataclass(frozen=True)
class Balance:
    linear_error: float
    angular_error: float
    max_gap_m: float
    min_contact_steps: float

    @property
    def passed(self) -> bool:
        """Whether impulse errors, contact gap and time resolution are all in bounds.

        Limits: 5% relative impulse error, 5 mm gap, and at least ten substeps
        per contact time constant.
        """
        return (
            max(self.linear_error, self.angular_error) <= 0.05
            and self.max_gap_m <= 0.005
            and self.min_contact_steps >= 10
        )


def assess(steps: Sequence[ContactStep]) -> Balance:
    """Bound the worst cumulative discrepancy so cancelling errors remain visible."""
    if not steps:
        raise ValueError("Expected a nonempty rollout")
    for i, s in enumerate(steps):
        if (
            not np.isfinite(
                [s.time_s, s.penetration_m, s.lift_m, s.contact_steps]
            ).all()
            or min(s.penetration_m, s.lift_m) < 0
        ):
            raise ValueError("Invalid contact evidence")
        if any(
            v.shape != (6,) or not np.isfinite(v).all()
            for v in (s.before, s.after, s.impulse)
        ):
            raise ValueError("Expected finite spatial vectors")
        if i and (
            abs(s.time_s - steps[i - 1].time_s - DT) > 1e-12
            or not np.array_equal(s.before, steps[i - 1].after)
        ):
            raise ValueError("Expected contiguous substeps")
    integrated = np.cumsum([s.impulse for s in steps], axis=0)
    residual = np.stack([s.after for s in steps]) - steps[0].before - integrated

    def relative(part: slice) -> float:
        peak = np.linalg.norm(integrated[:, part], axis=1).max()
        error = np.linalg.norm(residual[:, part], axis=1).max()
        if not np.isfinite([peak, error]).all():
            raise ValueError("Nonfinite impulse balance")
        return float(error / peak) if peak else (0.0 if not error else np.inf)

    return Balance(
        relative(slice(3)),
        relative(slice(3, None)),
        max(max(s.penetration_m, s.lift_m) for s in steps),
        min(s.contact_steps for s in steps),
    )


def _momentum(mj: Any, m: Any, d: Any) -> Array:
    mj.mj_subtreeVel(m, d)
    linear = m.body_subtreemass[0] * d.subtree_linvel[0]
    return np.r_[linear, d.subtree_angmom[0] + np.cross(d.subtree_com[0], linear)]


class FlexContact:
    """Own stepping and external loads on a dedicated adapter. Commands remain caller-owned."""

    def __init__(
        self, adapter: NativeMujocoFullBodyModel, params: BushingParameters
    ) -> None:
        import mujoco as mj

        self._mj = mj
        self._adapter = adapter
        self._params = params
        self._stiffer = params.scaled(2)
        self._names = adapter.native_coordinate_order
        if not adapter.passive_coordinates:
            raise ValueError("Expected a flexible shaft")
        self._idle = [
            self._names.index(n)
            for n in (*ROOT_COORDINATES, *adapter.passive_coordinates)
        ]
        model = adapter.model
        self._feet = [
            model.site(site).id for site in adapter.metadata["contact_sites"].values()
        ]
        if not self._feet:
            raise ValueError("Expected contact sites")
        self._hand = model.site("native_closure_a").id
        self._club = model.site("native_closure_b").id
        self._weld = model.equality("native_grip").id
        model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
        model.opt.timestep = DT
        model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST

    def _contact_steps(self) -> float:
        """Fastest coupled normal elastic time scale, in native substeps."""
        a = self._adapter
        m, d = a.model, a.data
        rows = np.empty((len(self._feet), m.nv))
        jac = np.empty((3, m.nv))
        for row, site in zip(rows, self._feet, strict=True):
            self._mj.mj_jacSite(m, d, jac, None, site)
            row[:] = np.asarray(a.ground_plane.normal) @ jac
        inverse = np.empty_like(rows)
        self._mj.mj_solveM(m, d, inverse, rows)
        omega2 = (
            a.contact_parameters.stiffness_n_m
            * np.linalg.eigvalsh(rows @ inverse.T)[-1]
        )
        if not np.isfinite(omega2) or omega2 <= 0 or omega2 * (10 * DT) ** 2 > 1:
            raise ValueError("Contact requires at least ten substeps per time constant")
        return float(1 / (np.sqrt(omega2) * DT))

    def _depths(self) -> list[float]:
        a = self._adapter
        q = dict(zip(self._names, a.data.qpos, strict=True))
        return [depth for _, depth in a.contact_sphere_points(q).values()]

    def step(self) -> ContactStep:
        """Advance the state set by the named plant, without invoking the rigid KKT solve."""
        a, mj = self._adapter, self._mj
        m, d = a.model, a.data
        if not np.isfinite(d.time) or d.time + DT <= d.time:
            raise ValueError("Expected an advancing finite time")
        if not np.isfinite(d.qfrc_applied).all() or np.any(d.qfrc_applied[self._idle]):
            raise ValueError("Commands must be finite with root and shaft unactuated")
        if (
            m.opt.timestep != DT
            or not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT
            or m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST
        ):
            raise ValueError("Native contact or integration settings changed")
        d.eq_active[self._weld] = False
        depths = self._depths()
        _, _, samples = a.generalized_forces(
            dict(zip(self._names, d.qpos, strict=True)),
            dict(zip(self._names, d.qvel, strict=True)),
        )
        resolution = self._contact_steps()
        before = _momentum(mj, m, d)
        start = d.time
        loads = d.xfrc_applied
        ground = loads[:, :3].sum(axis=0)
        weight = m.body_subtreemass[0] * m.opt.gravity
        moment = (loads[:, 3:] + np.cross(d.xipos, loads[:, :3])).sum(axis=0)
        impulse = (
            DT * np.r_[ground + weight, moment + np.cross(d.subtree_com[0], weight)]
        )
        hand, club = (site_state(mj, m, d, i) for i in (self._hand, self._club))
        grip = bushing_wrench(self._params, hand, club)
        stiffer = bushing_wrench(self._stiffer, hand, club)
        # Apply both reactions at the same world point to conserve angular momentum.
        for site, sign in ((self._club, 1), (self._hand, -1)):
            body = m.site_bodyid[site]
            arm = club.position_m - d.xipos[body]
            loads[body, :3] += sign * grip.force_n
            loads[body, 3:] += sign * (grip.moment_nm + np.cross(arm, grip.force_n))
        if (
            not np.isfinite(loads).all()
            or not np.isfinite(stiffer.force_n).all()
            or not np.isfinite(stiffer.moment_nm).all()
        ):
            raise ValueError("Invalid spatial loads")
        q0 = d.qpos.copy()
        mj.mj_step(m, d)
        # Snapshot the step's loads before refreshing the bias at the new pose.
        force = d.qfrc_smooth + d.qfrc_bias + d.qfrc_constraint - d.qfrc_spring
        work = float(force @ (d.qpos - q0))
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        after = _momentum(mj, m, d)
        depths.extend(self._depths())
        if (
            np.any(d.warning.number)
            or not np.isfinite(np.r_[before, after, impulse, depths]).all()
        ):
            raise ValueError("Invalid native contact step")
        return ContactStep(
            start,
            before,
            after,
            impulse,
            ground,
            grip,
            stiffer,
            resolution,
            max(0.0, max(depths)),
            max(0.0, -min(depths)),
            work,
            total_normal_force(samples),
        )
