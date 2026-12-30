"""Named flexible golfer state and the passive driver release check (#17953)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.engines.physics_engines.mujoco.python.native_model import _pack_vector
from src.engines.physics_engines.mujoco.python.shaft_chain_mjcf import (
    TIP_SITE,
    export_clamped_shaft_mjcf,
)
from src.shared.python.motion_matching.club_models import DRIVER
from src.shared.python.motion_matching.club_shaft_chain import (
    build_shaft_chain,
    clamped_shaft_document,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

Array = NDArray[np.float64]


class NamedFlexPlant:
    """Bind a compiled scalar-joint adapter to complete, named SI vectors.

    State and command writes target the adapter's existing MjData. The adapter
    verifies scalar joints, so qpos and DOF addresses agree for each name.
    """

    def __init__(self, adapter: NativeMujocoFullBodyModel) -> None:
        self.names = tuple(adapter.coordinate_order)
        native = adapter.native_coordinate_order
        self._indices = {name: i for i, name in enumerate(native)}
        if len(self.names) != len(native) or set(self.names) != set(native):
            raise ValueError("Expected the compiled joint inventory")
        shaft = set(adapter.passive_coordinates)
        springs = {n for n in native if adapter.model.joint(n).stiffness[0] > 0}
        if (
            not shaft
            or len(shaft) != len(adapter.passive_coordinates)
            or shaft != springs
            or not set(ROOT_COORDINATES) <= set(native)
        ):
            raise ValueError("Expected a flexible shaft and all pelvis root joints")
        idle = shaft.union(ROOT_COORDINATES)
        self.controls = tuple(n for n in self.names if n not in idle)
        self._idle = [self._indices[n] for n in idle]
        self._data = adapter.data

    def _pack(self, values: Mapping[str, float]) -> Array:
        return _pack_vector(self._indices, values, len(self.names))

    def set_state(self, q: Mapping[str, float], v: Mapping[str, float]) -> None:
        """Validate both maps before writing positions and velocities."""
        positions, rates = self._pack(q), self._pack(v)
        self._data.qpos[:] = positions
        self._data.qvel[:] = rates

    def state(self) -> tuple[dict[str, float], dict[str, float]]:
        """Return detached position and velocity snapshots in specification order."""

        def unpack(values: Array) -> dict[str, float]:
            if not np.isfinite(values).all():
                raise ValueError("Plant state must be finite")
            return {name: float(values[self._indices[name]]) for name in self.names}

        return unpack(self._data.qpos), unpack(self._data.qvel)

    def command(self, effort: Mapping[str, float]) -> None:
        """Replace commanded generalized forces, including explicit idle zeros."""
        forces = self._pack(effort)
        if np.any(forces[self._idle] != 0):
            raise ValueError("Root and shaft joints are unactuated")
        self._data.qfrc_applied[:] = forces


@dataclass(frozen=True)
class ShaftConvergence:
    """Peak clubhead speeds and world-space position disagreement."""

    coarse_peak_m_s: float
    fine_peak_m_s: float
    trajectory_rms_m: float

    def __post_init__(self) -> None:
        peaks = (self.coarse_peak_m_s, self.fine_peak_m_s)
        if not np.isfinite(peaks).all() or min(peaks) <= 0:
            raise ValueError("Both peak speeds must be positive and finite")
        if not np.isfinite(self.trajectory_rms_m) or self.trajectory_rms_m < 0:
            raise ValueError("Trajectory RMS must be nonnegative and finite")

    @property
    def relative_peak_error(self) -> float:
        """Peak-speed difference as a dimensionless fraction of the fine-step peak."""
        return abs(self.coarse_peak_m_s - self.fine_peak_m_s) / self.fine_peak_m_s

    @property
    def passed(self) -> bool:
        """Whether peaks agree within 1% and trajectory RMS is below 2 mm."""
        return self.relative_peak_error < 0.01 and self.trajectory_rms_m < 0.002


def _release(xml: str, step_s: float) -> tuple[Array, float]:
    """Release a static 20 mm tip bend in zero gravity with the grip fixed."""
    import mujoco as mj

    model = mj.MjModel.from_xml_string(xml)
    model.opt.timestep = step_s
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    data = mj.MjData(model)
    tip = model.site(TIP_SITE).id
    mj.mj_forward(model, data)
    jac = np.zeros((3, model.nv))
    mj.mj_jacSite(model, data, jac, None, tip)
    shape = jac[2] / model.jnt_stiffness[model.dof_jntid]
    data.qpos[:] = shape * (0.020 / (jac[2] @ shape))
    steps = round(0.5 / step_s)
    path = np.empty((steps + 1, 3))
    velocity = np.empty(6)
    speeds = np.empty(steps + 1)
    for i in range(steps + 1):
        if i:
            mj.mj_step(model, data)
        # mj_step advances q and v after evaluating the sites.
        mj.mj_forward(model, data)
        path[i] = data.site_xpos[tip]
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_SITE, tip, velocity, 0)
        speeds[i] = np.linalg.norm(velocity[3:])
    if (
        np.any(data.warning.number)
        or not np.isfinite(path).all()
        or not np.isfinite(speeds).all()
    ):
        raise ValueError("Invalid passive shaft trajectory")
    return path, float(speeds.max())


def shaft_step_halving() -> ShaftConvergence:
    """Compare native peaks and aligned trajectories at 0.25 and 0.125 ms."""
    xml = export_clamped_shaft_mjcf(clamped_shaft_document(build_shaft_chain(DRIVER)))
    coarse, peak = _release(xml, 0.00025)
    fine, reference = _release(xml, 0.000125)
    rms = np.sqrt(np.mean(np.sum((coarse - fine[::2]) ** 2, axis=1)))
    return ShaftConvergence(peak, reference, float(rms))
