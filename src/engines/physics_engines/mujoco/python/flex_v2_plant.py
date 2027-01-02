"""Joint-name interface and passive-shaft step-halving check for full_body_skinned_flex_v2.

WP1 (Panel th_ec1ce57b539d, #17953): deterministic joint-name mapping and
state/control facade over MuJoCo MjModel/MjData decoupled from raw qpos/qvel
indices, plus mj_step passive-shaft step-halving verification (0.25 vs 0.125 ms).
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.contracts import ensure, require
from src.shared.python.model_appearance.golfer_model_versions import (
    current_golfer_model,
    require_current_golfer_model,
)
from src.shared.python.motion_matching.club_shaft_chain import (
    passive_coordinates,
    shaft_model,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.same_input.integrator import ROOT_COORDINATES

Array: TypeAlias = NDArray[np.float64]
IdxArray: TypeAlias = NDArray[np.intp]
SpaceKind: TypeAlias = Literal["qpos", "qvel"]
TorqueCallback: TypeAlias = Callable[[float, "PlantState"], Mapping[str, float]]

DEFAULT_COARSE_DT_S: float = 2.5e-4
DEFAULT_FINE_DT_S: float = 1.25e-4
DEFAULT_INTEGRATOR: str = "implicitfast"
SUPPORTED_INTEGRATORS: tuple[str, ...] = ("implicitfast", "implicit", "RK4", "Euler")
MAX_STEP_HALVING_PEAK_SPEED_DIFF_PCT: float = 1.0
MAX_STEP_HALVING_RMS_TRAJECTORY_MM: float = 2.0
CLUBHEAD_FRAME_NAME: str = "Clubhead"
_ROOT_SET: frozenset[str] = frozenset(ROOT_COORDINATES)


def _finite(val: object, label: str, *, positive: bool = False) -> float:
    is_num = isinstance(val, (numbers.Real, np.floating, np.integer))
    require(not isinstance(val, (bool, np.bool_)) and is_num, f"{label} not real", val)
    scalar = float(val)  # type: ignore[arg-type]
    require(math.isfinite(scalar), f"{label} must be finite", val)
    if positive:
        require(scalar > 0.0, f"{label} must be positive", scalar)
    return scalar


def _vec(values: Array, n: int, label: str) -> Array:
    arr = np.asarray(values, dtype=np.float64)
    require(arr.shape == (n,) and bool(np.all(np.isfinite(arr))), f"Bad {label}")
    return arr


@dataclass(frozen=True)
class PlantState:
    time_s: float
    qpos: Mapping[str, float]
    qvel: Mapping[str, float]


@dataclass(frozen=True)
class StepHalvingResult:
    coarse_dt_s: float
    fine_dt_s: float
    duration_s: float
    integrator: str
    coarse_peak_clubhead_speed_m_s: float
    fine_peak_clubhead_speed_m_s: float
    peak_speed_diff_pct: float
    rms_trajectory_diff_mm: float
    passed: bool


class FlexV2JointMap:
    """Deterministic joint-name map decoupled from MuJoCo qpos/qvel order."""

    def __init__(
        self, model: Any, spec_order: Sequence[str], passive_names: Sequence[str]
    ) -> None:
        mj: Any = import_module("mujoco")
        names = tuple(spec_order)
        require(bool(names) and len(set(names)) == len(names), "Unique joints")
        scalar = {int(mj.mjtJoint.mjJNT_SLIDE), int(mj.mjtJoint.mjJNT_HINGE)}
        qpos_map: dict[str, int] = {}
        dof_map: dict[str, int] = {}
        for name in names:
            jid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name))
            require(jid >= 0, f"Joint {name!r} missing", name)
            require(int(model.jnt_type[jid]) in scalar, f"Joint {name!r} not scalar")
            qpos_map[name] = int(model.jnt_qposadr[jid])
            dof_map[name] = int(model.jnt_dofadr[jid])
        nq, nv = int(model.nq), int(model.nv)
        require(nq == len(names) and nv == len(names), "Scalar 1-DOF joints required")
        require(all(r in dof_map for r in ROOT_COORDINATES), "Missing root joints")
        passive = tuple(n for n in names if n in set(passive_names))
        require(bool(passive), "Passive flexible-shaft joints required")
        passive_set = frozenset(passive)
        self.nq, self.nv = nq, nv
        self.joint_names = names
        self.native_joint_names = tuple(sorted(names, key=dof_map.__getitem__))
        self.root_joints = ROOT_COORDINATES
        self.passive_shaft_joints = passive
        self.actuated_joints = tuple(
            n for n in names if n not in _ROOT_SET and n not in passive_set
        )
        self.human_joints = tuple(n for n in names if n not in passive_set)
        self._maps: dict[SpaceKind, Mapping[str, int]] = {
            "qpos": MappingProxyType(qpos_map),
            "qvel": MappingProxyType(dof_map),
        }
        self._idx: dict[SpaceKind, IdxArray] = {
            "qpos": np.array([qpos_map[n] for n in names], dtype=np.intp),
            "qvel": np.array([dof_map[n] for n in names], dtype=np.intp),
        }
        self._passive_set = passive_set
        self._root_idx = self.dof_indices(ROOT_COORDINATES)
        self._shaft_idx = self.dof_indices(passive)

    def qpos_index(self, name: str) -> int:
        require(name in self._maps["qpos"], f"Unknown joint name: {name!r}", name)
        return self._maps["qpos"][name]

    def dof_index(self, name: str) -> int:
        require(name in self._maps["qvel"], f"Unknown joint name: {name!r}", name)
        return self._maps["qvel"][name]

    def dof_indices(self, names: Sequence[str] | None = None) -> IdxArray:
        if names is None:
            return self._idx["qvel"].copy()
        return np.array([self.dof_index(n) for n in names], dtype=np.intp)

    def pack(
        self,
        values: Mapping[str, float],
        *,
        space: SpaceKind = "qpos",
        allow_partial: bool = False,
    ) -> Array:
        require(isinstance(values, Mapping) and space in self._maps, "Invalid pack")
        table = self._maps[space]
        unknown = [k for k in values if k not in table]
        require(not unknown, f"Unknown joint name(s) in {space}", unknown)
        if not allow_partial:
            missing = [k for k in self.joint_names if k not in values]
            require(not missing, f"Missing joint name(s) in {space}", missing)
        out = np.zeros(self.nq if space == "qpos" else self.nv, dtype=np.float64)
        for name, raw in values.items():
            out[table[name]] = _finite(raw, f"{space}[{name!r}]")
        ensure(bool(np.all(np.isfinite(out))), f"Packed {space} non-finite")
        return out

    def unpack(self, vector: Array, *, space: SpaceKind = "qpos") -> dict[str, float]:
        require(space in self._idx, f"Unknown space {space!r}", space)
        vec = _vec(vector, self.nq if space == "qpos" else self.nv, space)
        return dict(
            zip(self.joint_names, map(float, vec[self._idx[space]]), strict=True)
        )

    def pack_control(self, torques: Mapping[str, float]) -> Array:
        """Pack named torques enforcing 0 N / 0 N*m root wrench and 0 shaft torque."""
        require(isinstance(torques, Mapping), "torques must be a mapping")
        dof_map = self._maps["qvel"]
        unknown = [k for k in torques if k not in dof_map]
        require(not unknown, "Unknown joint name(s) in torques", unknown)
        out = np.zeros(self.nv, dtype=np.float64)
        for name, raw in torques.items():
            val = _finite(raw, f"torques[{name!r}]")
            if name in _ROOT_SET:
                require(val == 0.0, f"Commanded root wrench on {name!r} != 0", val)
            if name in self._passive_set:
                require(val == 0.0, f"Passive shaft torque on {name!r} != 0", val)
            out[dof_map[name]] = val
        ok_zero = bool(np.all(out[self._root_idx] == 0.0)) and bool(
            np.all(out[self._shaft_idx] == 0.0)
        )
        ensure(bool(np.all(np.isfinite(out))) and ok_zero, "Invalid packed control")
        return out

    def spec_to_native(self, vec: Array, *, space: SpaceKind = "qpos") -> Array:
        require(space in self._idx, f"Unknown space {space!r}", space)
        n = self.nq if space == "qpos" else self.nv
        out = np.empty(n, dtype=np.float64)
        out[self._idx[space]] = _vec(vec, n, f"{space}_spec")
        return out

    def native_to_spec(self, vec: Array, *, space: SpaceKind = "qpos") -> Array:
        require(space in self._idx, f"Unknown space {space!r}", space)
        n = self.nq if space == "qpos" else self.nv
        return _vec(vec, n, f"{space}_native")[self._idx[space]].copy()


class FlexV2Plant:
    """State/control facade over MuJoCo's full_body_skinned_flex_v2 plant."""

    def __init__(
        self,
        spec_bytes: bytes,
        *,
        timestep_s: float = DEFAULT_COARSE_DT_S,
        integrator: str = DEFAULT_INTEGRATOR,
        require_current_model: bool = False,
    ) -> None:
        dt = _finite(timestep_s, "timestep_s", positive=True)
        mj: Any = import_module("mujoco")
        require(integrator in SUPPORTED_INTEGRATORS, f"Bad integrator {integrator!r}")
        spec = json.loads(spec_bytes)
        require(shaft_model(spec) == "chain", "FlexV2Plant requires chain shaft spec")
        if require_current_model:
            require_current_golfer_model(spec)
        xml, meta = export_full_body_mjcf(spec_bytes)
        model = mj.MjModel.from_xml_string(xml)
        model.opt.timestep = dt
        model.opt.integrator = int(
            getattr(mj.mjtIntegrator, f"mjINT_{integrator.upper()}")
        )
        data = mj.MjData(model)
        self._mj, self._spec_bytes = mj, bytes(spec_bytes)
        self._require_current = require_current_model
        self.integrator, self.timestep_s = integrator, dt
        self.model, self.data = model, data
        ver = (
            current_golfer_model().version
            if require_current_model
            else spec.get("schema_version", "full-body-v1")
        )
        self.model_version = str(ver)
        self.joint_map = FlexV2JointMap(
            model, meta["coordinate_order"], passive_coordinates(spec)
        )
        self._sites = {n: int(model.site(s).id) for n, s in meta["frame_sites"].items()}
        mj.mj_forward(model, data)

    @classmethod
    def from_reference(cls, club: str = "driver", **kwargs: Any) -> FlexV2Plant:
        raw = json.dumps(reference_spec(club)).encode("utf-8")
        return cls(raw, require_current_model=True, **kwargs)

    @classmethod
    def from_spec(
        cls, spec: Mapping[str, Any] | bytes | bytearray, **kwargs: Any
    ) -> FlexV2Plant:
        is_b = isinstance(spec, (bytes, bytearray))
        return cls(
            bytes(spec) if is_b else json.dumps(dict(spec)).encode("utf-8"), **kwargs
        )

    def clone_with_timestep(
        self, timestep_s: float, *, integrator: str | None = None
    ) -> FlexV2Plant:
        return FlexV2Plant(
            self._spec_bytes,
            timestep_s=timestep_s,
            integrator=self.integrator if integrator is None else integrator,
            require_current_model=self._require_current,
        )

    def _ensure_finite_state(self, *, check_acc: bool = False) -> None:
        ok = bool(np.all(np.isfinite(self.data.qpos))) and bool(
            np.all(np.isfinite(self.data.qvel))
        )
        if check_acc:
            ok = ok and bool(np.all(np.isfinite(self.data.qacc)))
        ensure(ok, "Non-finite plant state")

    def reset(self) -> PlantState:
        self._mj.mj_resetData(self.model, self.data)
        self.data.qfrc_applied[:], self.data.xfrc_applied[:] = 0.0, 0.0
        self._mj.mj_forward(self.model, self.data)
        return self.get_state()

    def get_state(self) -> PlantState:
        return PlantState(
            float(self.data.time),
            MappingProxyType(self.joint_map.unpack(self.data.qpos, space="qpos")),
            MappingProxyType(self.joint_map.unpack(self.data.qvel, space="qvel")),
        )

    def set_state(
        self,
        qpos: Mapping[str, float],
        qvel: Mapping[str, float] | None = None,
        *,
        allow_partial: bool = False,
        time_s: float | None = None,
    ) -> PlantState:
        self.data.qpos[:] = self.joint_map.pack(qpos, allow_partial=allow_partial)
        self.data.qvel[:] = (
            np.zeros(self.joint_map.nv, dtype=np.float64)
            if qvel is None
            else self.joint_map.pack(qvel, space="qvel", allow_partial=allow_partial)
        )
        if time_s is not None:
            t_val = _finite(time_s, "time_s")
            require(t_val >= 0.0, "time_s must be non-negative", t_val)
            self.data.time = t_val
        self._mj.mj_forward(self.model, self.data)
        self._ensure_finite_state()
        return self.get_state()

    def commanded_root_wrench(self) -> Array:
        idx = self.joint_map.dof_indices(self.joint_map.root_joints)
        return np.asarray(self.data.qfrc_applied[idx], dtype=np.float64).copy()

    def assert_zero_root_wrench(self) -> None:
        require(
            bool(np.all(self.commanded_root_wrench() == 0.0)),
            "Commanded root wrench must be 0",
        )

    def set_joint_torques(self, torques: Mapping[str, float]) -> Array:
        qfrc = self.joint_map.pack_control(torques)
        self.data.qfrc_applied[:] = qfrc
        ensure(bool(np.all(self.commanded_root_wrench() == 0.0)), "Root wrench != 0")
        return qfrc.copy()

    def step(
        self, torques: Mapping[str, float] | None = None, *, n_steps: int = 1
    ) -> PlantState:
        is_int = not isinstance(n_steps, bool) and isinstance(n_steps, int)
        require(is_int and n_steps >= 1, "n_steps must be >= 1", n_steps)
        if torques is not None:
            self.set_joint_torques(torques)
        self.assert_zero_root_wrench()
        shaft = self.joint_map.dof_indices(self.joint_map.passive_shaft_joints)
        require(bool(np.all(self.data.qfrc_applied[shaft] == 0.0)), "Shaft != 0")
        for _ in range(n_steps):
            self._mj.mj_step(self.model, self.data)
        self._ensure_finite_state(check_acc=True)
        ensure(bool(np.all(self.commanded_root_wrench() == 0.0)), "Root wrench != 0")
        return self.get_state()

    def site_kinematics(self, frame_name: str) -> tuple[Array, Array]:
        require(frame_name in self._sites, f"Unknown frame site: {frame_name!r}")
        sid, vel6 = self._sites[frame_name], np.zeros(6, dtype=np.float64)
        self._mj.mj_objectVelocity(
            self.model, self.data, self._mj.mjtObj.mjOBJ_SITE, sid, vel6, 0
        )
        pos = np.asarray(self.data.site_xpos[sid], dtype=np.float64).copy()
        return pos, vel6[3:].copy()

    def clubhead_kinematics(self) -> tuple[Array, Array]:
        return self.site_kinematics(CLUBHEAD_FRAME_NAME)


def _rollout_clubhead(
    plant: FlexV2Plant,
    q0: Mapping[str, float],
    v0: Mapping[str, float] | None,
    torque_fn: TorqueCallback | None,
    n_samples: int,
    substeps: int,
) -> tuple[Array, float]:
    plant.reset()
    state = plant.set_state(q0, v0, allow_partial=True, time_s=0.0)
    positions = np.empty((n_samples + 1, 3), dtype=np.float64)
    pos, vel = plant.clubhead_kinematics()
    positions[0], peak = pos, float(np.linalg.norm(vel))
    for k in range(1, n_samples + 1):
        for _ in range(substeps):
            tau = None if torque_fn is None else torque_fn(state.time_s, state)
            state = plant.step(tau, n_steps=1)
            pos, vel = plant.clubhead_kinematics()
            peak = max(peak, float(np.linalg.norm(vel)))
        positions[k] = pos
    return positions, peak


def verify_passive_shaft_step_halving(
    plant: FlexV2Plant,
    *,
    initial_qpos: Mapping[str, float] | None = None,
    initial_qvel: Mapping[str, float] | None = None,
    torque_fn: TorqueCallback | None = None,
    duration_s: float = 0.25,
    coarse_dt_s: float = DEFAULT_COARSE_DT_S,
    fine_dt_s: float = DEFAULT_FINE_DT_S,
    integrator: str | None = None,
    peak_speed_threshold_pct: float = MAX_STEP_HALVING_PEAK_SPEED_DIFF_PCT,
    rms_trajectory_threshold_mm: float = MAX_STEP_HALVING_RMS_TRAJECTORY_MM,
) -> StepHalvingResult:
    """Verify deterministic mj_step step-halving convergence on the passive shaft."""
    dur = _finite(duration_s, "duration_s", positive=True)
    dt_c = _finite(coarse_dt_s, "coarse_dt_s", positive=True)
    dt_f = _finite(fine_dt_s, "fine_dt_s", positive=True)
    speed_tol = _finite(peak_speed_threshold_pct, "speed_tol", positive=True)
    rms_tol = _finite(rms_trajectory_threshold_mm, "rms_tol", positive=True)
    require(dt_c > dt_f, "coarse_dt_s must exceed fine_dt_s")
    ratio = int(round(dt_c / dt_f))
    require(ratio >= 2 and abs(dt_c / dt_f - ratio) <= 1e-9 * ratio, "Integer ratio")
    n_c = int(round(dur / dt_c))
    require(n_c >= 1 and abs(dur / dt_c - n_c) <= 1e-6 * n_c, "Aligned duration")

    if initial_qpos is None and initial_qvel is None and torque_fn is None:
        passive = plant.joint_map.passive_shaft_joints
        targets = [n for n in passive if "_bend_x_" in n] or list(passive)
        denom = max(len(targets) - 1, 1)
        q0: Mapping[str, float] = {
            n: 0.06 - 0.03 * (i / denom) for i, n in enumerate(targets)
        }
    else:
        q0 = initial_qpos or {}
    chosen = plant.integrator if integrator is None else integrator
    pc = plant.clone_with_timestep(dt_c, integrator=chosen)
    pf = plant.clone_with_timestep(dt_f, integrator=chosen)
    pos_c, peak_c = _rollout_clubhead(pc, q0, initial_qvel, torque_fn, n_c, 1)
    pos_f, peak_f = _rollout_clubhead(pf, q0, initial_qvel, torque_fn, n_c, ratio)
    ensure(peak_f > 0.0, "Step-halving requires non-zero clubhead motion", peak_f)
    diffs_m = np.linalg.norm(pos_c - pos_f, axis=1)
    peak_diff_pct = abs(peak_c - peak_f) / peak_f * 100.0
    rms_mm = float(np.sqrt(np.mean(diffs_m**2))) * 1000.0
    ensure(math.isfinite(peak_diff_pct) and math.isfinite(rms_mm), "Finite metrics")
    ok = peak_diff_pct < speed_tol and rms_mm < rms_tol
    return StepHalvingResult(
        dt_c, dt_f, dur, chosen, peak_c, peak_f, peak_diff_pct, rms_mm, ok
    )
