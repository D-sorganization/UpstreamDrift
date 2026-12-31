"""Bounded joint-only inverse dynamics and native feedback (#17955)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from defusedxml.ElementTree import fromstring, tostring
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
from src.shared.python.motion_matching.contact_law import ContactSample
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

from .flex_contact import total_normal_force

Array = NDArray[np.float64]
State = Mapping[str, float]
_TRUNK = ("TorsoInput", "SpineInputX", "SpineInputY")


@dataclass(frozen=True)
class Reference:
    """Corrected SI accelerations and remaining mixed-unit root effort norm."""

    acceleration: dict[str, float]
    residual: float
    normal_force_n: float
    feedforward_nm: tuple[float, ...]


class FlexControl(NativeMujocoFullBodyModel):
    """Dedicated actuated adapter. Prepare a reference, then drive before each step."""

    def __init__(self, model_bytes: bytes, *, limit_nm: float) -> None:
        if not np.isfinite(limit_nm) or limit_nm <= 0:
            raise ValueError("Expected a finite positive torque limit")
        self._limit = limit_nm
        self._reference = NativeMujocoFullBodyModel(model_bytes)
        if not self._reference.passive_coordinates:
            raise ValueError("Expected a flexible shaft")
        super().__init__(model_bytes)
        self._root = [self._indices[n] for n in ROOT_COORDINATES]
        self._adjust = self._root + [self._indices[n] for n in _TRUNK]
        self._act = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        self._wrist = np.array(
            [n.startswith(("LWInput", "RWInput")) for n in self._controls]
        )
        self._ready = False

    def _build_model(self, xml: str) -> tuple[Any, Any]:
        """Compile unit-gear affine servos. No transmission reaches root or shaft."""
        root = fromstring(xml)
        root.find("option").set("integrator", "implicitfast")
        root.find("option").set("timestep", "0.00025")
        actuators = root.makeelement("actuator", {})
        root.append(actuators)
        idle = {*ROOT_COORDINATES, *self._reference.passive_coordinates}
        self._controls = [n for n in self._reference.coordinate_order if n not in idle]
        for name in self._controls:
            attributes = {
                "name": name,
                "joint": name,
                "biastype": "affine",
                "forcelimited": "true",
                "forcerange": f"{-self._limit} {self._limit}",
            }
            actuators.append(root.makeelement("general", attributes))
        self.xml = tostring(root, encoding="unicode")
        self.metadata["mjcf_sha256"] = hashlib.sha256(self.xml.encode()).hexdigest()
        return super()._build_model(self.xml)

    def _jac(self, data: Any, site: int) -> Array:
        jac = np.empty((3, self.model.nv))
        self._mj.mj_jacSite(data.model, data, jac, None, site)
        return jac

    def prepare(self, q: State, v: State, acceleration: State) -> Reference:
        """Fit a small root/trunk acceleration change against actual modeled support."""
        self._ready = False
        ref = self._reference
        ref.contact_parameters = self.contact_parameters
        acc = self._vector(acceleration)
        bias, ground, samples = ref.generalized_forces(q, v)
        mass = full_mass_matrix(self._mj, ref.model, ref.data)
        effort = mass @ acc + bias - ground
        root = effort[self._root]
        if np.linalg.norm(root) > 1e-8:
            block = mass[np.ix_(self._root, self._adjust)]
            fit = lsq_linear(
                np.vstack((block, 0.1 * np.eye(len(self._adjust)))),
                np.r_[-root, np.zeros(len(self._adjust))],
                bounds=(-2.0, 2.0),
                method="bvls",
            )
            if not fit.success:
                raise ValueError("Support correction did not converge")
            acc[self._adjust] += fit.x
            effort = mass @ acc + bias - ground
        if not np.isfinite(effort).all():
            raise ValueError("Nonfinite inverse dynamics")
        self._feed = effort[self._act]
        self._stance = {}
        for name, sample in samples.items():
            if np.any(sample.normal_force_n):
                site = ref.model.site(ref.metadata["contact_sites"][name]).id
                self._stance[name] = (
                    site,
                    ref.data.site_xpos[site].copy(),
                    self._jac(ref.data, site) @ ref.data.qvel,
                )
        self._ready = True
        return Reference(
            dict(zip(self.native_coordinate_order, acc, strict=True)),
            float(np.linalg.norm(effort[self._root])),
            total_normal_force(samples),
            tuple(self._feed),
        )

    def _stabilize(self, live: Mapping[str, ContactSample]) -> Array:
        """Apply virtual foot springs only where reference and plant both carry load."""
        d = self.data
        torque = np.zeros(self.model.nv)
        for name, (site, target, velocity) in self._stance.items():
            if np.any(live[name].normal_force_n):
                jac = self._jac(d, site)
                force = 2000 * (target - d.site_xpos[site]) + 100 * (
                    velocity - jac @ d.qvel
                )
                torque += jac.T @ force
        return torque[self._act]

    def drive(self, impact_offset_s: float, *, feedback: bool = True) -> None:
        """Set the next native actuator command at signed time relative to impact."""
        m, d = self.model, self.data
        if not self._ready or not np.isfinite(impact_offset_s):
            raise ValueError("Prepare a reference and supply a finite impact offset")
        integrators = self._mj.mjtIntegrator
        if np.any(d.qfrc_applied) or m.opt.integrator != integrators.mjINT_IMPLICITFAST:
            raise ValueError("Expected implicitfast and no externally commanded effort")
        if not m.actuator_forcelimited.all() or not np.all(
            m.actuator_forcerange == [-self._limit, self._limit]
        ):
            raise ValueError("Actuator force limits changed")
        names = self.native_coordinate_order
        _, _, live = self.generalized_forces(
            dict(zip(names, d.qpos, strict=True)), dict(zip(names, d.qvel, strict=True))
        )
        gains = np.zeros((m.nu, 2))
        ctrl = self._feed.copy()
        if feedback:
            gains[:] = (160, 8)
            if abs(impact_offset_s) <= 0.020:
                gains[self._wrist] *= 0.25
            ref = self._reference.data
            ctrl += (
                gains[:, 0] * ref.qpos[self._act] + gains[:, 1] * ref.qvel[self._act]
            )
            ctrl += self._stabilize(live)
        if not np.isfinite(ctrl).all():
            raise ValueError("Nonfinite actuator command")
        m.actuator_biasprm[:, 1:3] = -gains
        d.ctrl[:] = ctrl
