"""Opt-in matched baseline and guarded wrist replay after WP3 (#17984)."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import mujoco as mj
import numpy as np
from defusedxml.ElementTree import fromstring, tostring
from numpy.typing import NDArray

from src.engines.native_replay_contracts import (
    require_native_step_clock,
    require_no_global_mujoco_callbacks,
)
from src.shared.python.anatomical_angles.wrist_rom import wrist_array
from src.shared.python.biomechanics.conventions import finite_scalar
from src.shared.python.biomechanics.grip_refit import GripStudy

from .native_torque_replay import _validate_unit_motors

Array = NDArray[np.float64]
Pixels = NDArray[np.uint8]


@dataclass(frozen=True)
class WristReplay:
    """Paired RGB frames and peak [force N, moment N m] per hand, left first."""

    xml: str
    caps_nm: Array
    steps: int
    limit_frames: int
    saturated_steps: int
    baseline_peaks: Array
    peaks: Array
    events: tuple[int, ...]
    rgb: Pixels

    @property
    def passed(self) -> bool:
        """Require five nonblank views per run and strict saturation below 2%."""
        return bool(
            self.limit_frames == 0
            and 50 * self.saturated_steps < self.steps
            and np.all(self.peaks <= self.baseline_peaks)
            and self.rgb.shape[:2] == (5, 2)
            and self.rgb.ndim == 5
            and self.rgb.shape[-1] == 3
            and np.ptp(self.rgb, axis=(2, 3)).any(axis=-1).all()
            and np.any(self.rgb[1:] != self.rgb[:-1], axis=(2, 3, 4)).all()
        )


def _calibrate(m: Any, q: Array) -> tuple[Array, Array, Array]:
    """Use the unconstrained inverse dynamics in actuator order."""
    _validate_unit_motors(m, mj)
    ids = m.actuator_trnid[:, 0]
    if (
        not m.nu
        or m.nq != m.nv
        or q.shape[1] != m.nq
        or len(set(ids)) != m.nu
        or m.jnt_limited[ids].any()
        or m.tendon_limited.any()
        or m.actuator_ctrllimited.any()
        or m.jnt_actfrclimited.any()
        or m.opt.disableflags
        or m.opt.disableactuator
        or m.opt.integrator != mj.mjtIntegrator.mjINT_EULER
    ):
        raise ValueError(
            "expected aligned, uncapped direct drives and native Euler steps"
        )
    v = np.gradient(q, m.opt.timestep, axis=0, edge_order=2)
    acc = np.gradient(v, m.opt.timestep, axis=0, edge_order=2)
    d = mj.MjData(m)
    required = np.empty((len(q), m.nu))
    for i in range(len(q)):
        d.qpos[:], d.qvel[:], d.qacc[:] = q[i], v[i], acc[i]
        mj.mj_inverse(m, d)
        required[i] = d.qfrc_inverse[m.jnt_dofadr[ids]]
    caps = 1.05 * np.max(np.abs(required), axis=0)
    if not np.isfinite(caps).all() or (caps <= 0).any() or d.warning.number.any():
        raise ValueError("missing finite nonzero inverse dynamics calibration")
    return v[0], required[:-1], caps


def _guard_xml(
    root: Any,
    m: Any,
    ranges: Mapping[str, tuple[float, float]],
    stiffness: float,
    caps: Array,
) -> str:
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("explicit radian XML required")
    joints = {j.get("name"): j for j in root.findall(".//worldbody//joint")}
    motors = {a.get("name"): a for a in root.findall("actuator/motor")}
    tendons = root.find("tendon")
    if tendons is None:
        tendons = root.makeelement("tendon", {})
        root.append(tendons)
    if len(ranges) != m.nu or len(motors) != m.nu:
        raise ValueError("one explicit motor and range per driven joint required")
    for i, cap in enumerate(caps):
        motor = motors[m.actuator(i).name]
        name = motor.attrib["joint"]
        if name not in ranges or name not in joints:
            raise ValueError("missing named wrist joint or range")
        bounds = wrist_array(ranges[name], "joint limits")
        if bounds.shape != (2,) or bounds[0] >= bounds[1]:
            raise ValueError("expected ordered lower and upper limits")
        lo, hi = bounds
        joints[name].attrib.update(limited="true", range=f"{lo} {hi}")
        motor.attrib.update(forcelimited="true", forcerange=f"{-cap} {cap}")
        margin = (hi - lo) * 0.1
        spring = tendons.makeelement(
            "fixed",
            {
                "stiffness": str(stiffness),
                "springlength": f"{lo + margin} {hi - margin}",
            },
        )
        tendons.append(spring)
        spring.append(spring.makeelement("joint", {"joint": name, "coef": "1"}))
    return tostring(root, encoding="unicode")


def _gauges(m: Any) -> list[int]:
    addresses, sites = [], []
    for side in ("left", "right"):
        for label, kind in (
            ("force", mj.mjtSensor.mjSENS_FORCE),
            ("moment", mj.mjtSensor.mjSENS_TORQUE),
        ):
            i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SENSOR, f"{side}_{label}")
            if i < 0 or m.sensor_type[i] != kind or m.sensor_cutoff[i] != 0:
                raise ValueError("missing or filtered bushing force or moment gauge")
            addresses.append(int(m.sensor_adr[i]))
            sites.append(m.sensor_objid[i])
    if sites[0] != sites[1] or sites[2] != sites[3] or sites[0] == sites[2]:
        raise ValueError("each hand needs its own collocated gauge pair")
    return addresses


def _run(
    m: Any,
    q0: Array,
    v0: Array,
    u: Array,
    events: tuple[int, ...],
    window: tuple[int, int],
) -> tuple[int, int, Array, Pixels]:
    d = mj.MjData(m)
    d.qpos[:], d.qvel[:] = q0, v0
    gauges = _gauges(m)
    frames = []
    peaks = np.zeros(4)
    hits = saturated = 0
    limits = m.jnt_limited.astype(bool)
    lo, hi = m.jnt_range[limits].T
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_AUTORESET)
    with mj.Renderer(m, height=200, width=320) as renderer:
        for i in range(len(u) + 1):
            if i < len(u):
                d.ctrl[:] = u[i]
            mj.mj_forward(m, d)
            if d.warning.number.any() or not all(
                np.isfinite(a).all() for a in (d.qpos, d.qvel, d.qacc, d.actuator_force)
            ):
                raise ValueError("invalid native replay")
            pos = d.qpos[m.jnt_qposadr[limits]]
            active = np.any(d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
            hits += int(active or (pos < lo).any() or (pos > hi).any())
            if window[0] <= i <= window[1]:
                loads = [np.linalg.norm(d.sensordata[a : a + 3]) for a in gauges]
                if not np.isfinite(loads).all():
                    raise ValueError("invalid bushing load")
                np.maximum(peaks, loads, out=peaks)
            if i in events:
                renderer.update_scene(d, camera="qc")
                frames.append(renderer.render().copy())
            if i < len(u):
                at_cap = np.abs(d.actuator_force) >= m.actuator_forcerange[:, 1]
                saturated += int(np.any(at_cap & m.actuator_forcelimited.astype(bool)))
                before = d.time
                mj.mj_step(m, d)
                require_native_step_clock(before, d.time, m.opt.timestep)
    return hits, saturated, peaks.reshape(2, 2), np.stack(frames)


def replay_wrist_limits(
    xml: str,
    study: GripStudy,
    *,
    ranges_rad: Mapping[str, tuple[float, float]],
    stiffness_nm_rad: float,
    events: tuple[int, ...],
    window: tuple[int, int],
    controls_nm: Array | None = None,
) -> WristReplay:
    """Replay identical open-loop torques in two fresh models without changing XML.

    Supply a passing full WP3 fit in native coordinate order and five event
    indices from address to impact. The inclusive window must contain impact.
    """
    if not isinstance(study, GripStudy):
        raise ValueError("a passing full WP3 refit is required")
    full = study.full
    if (
        not full.audit.passed
        or any(
            full is run
            for run in (study.no_trail, study.equal_weights, study.no_smoothing)
        )
        or full.trail_stiffness <= 0
        or full.smoothing_weight <= 0
        or full.roll_weight != study.no_trail.roll_weight
    ):
        raise ValueError("a passing full WP3 refit is required")
    q = wrist_array(full.q_rad, "WP3 trajectory")
    audit = full.audit
    k = finite_scalar(stiffness_nm_rad, "end stiffness")
    if (
        k <= 0
        or q.ndim != 2
        or len(q) != audit.wrist.frames
        or not isinstance(events, tuple)
        or not isinstance(window, tuple)
        or len(events) != 5
        or len(window) != 2
        or any(type(i) is not int or not 0 <= i < len(q) for i in events + window)
        or events[0] != 0
        or sorted(set(events)) != list(events)
        or events[-1] != audit.impact
        or not window[0] <= audit.impact <= window[1]
    ):
        raise ValueError("invalid stiffness, WP3 trajectory, events or impact window")
    require_no_global_mujoco_callbacks(mj)
    root = fromstring(xml)
    base = mj.MjModel.from_xml_string(xml)
    v0, inputs, caps = _calibrate(base, q)
    if controls_nm is not None:
        supplied = wrist_array(controls_nm, "drive torque")
        if supplied.shape != inputs.shape:
            raise ValueError("expected one actuator row per replay step")
        inputs = supplied.copy()
    guarded = _guard_xml(root, base, ranges_rad, k, caps)
    limited = mj.MjModel.from_xml_string(guarded)
    args = (q[0], v0, inputs, events, window)
    _, _, reference, original = _run(base, *args)
    hits, saturated, peaks, trial = _run(limited, *args)
    rgb = np.stack((original, trial), axis=1)
    for data in (rgb, caps, reference, peaks):
        data.setflags(write=False)
    return WristReplay(
        guarded, caps, len(inputs), hits, saturated, reference, peaks, events, rgb
    )
