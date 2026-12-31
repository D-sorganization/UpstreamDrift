"""Aligned SI tracking evidence and skinned MuJoCo comparisons (#17957)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _require(a: Array, *shape: int) -> None:
    if (
        a.shape != shape
        or not a.size
        or a.dtype.kind != "f"
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected finite floating-point samples of shape {shape}")


def overlay(target: Array, actual: Array) -> NDArray[np.uint8]:
    """Dark subjects on a light field. Red rollout, cyan target, neutral overlap."""
    return np.stack((target, actual, actual), axis=2).astype(np.uint8)


def render_comparison(
    spec: dict[str, Any], reference_q: Array, actual_q: Array, frames: Sequence[int]
) -> NDArray[np.uint8]:
    """Five face-on and down-line pairs in spec order. Cyan target, red rollout."""
    indices = np.asarray(frames)
    if (
        indices.shape != (5,)
        or indices.dtype.kind != "i"
        or indices[0] < 0
        or indices[-1] >= len(reference_q)
        or not np.all(indices[1:] > indices[:-1])
    ):
        raise ValueError("Select five ordered, distinct frames within the trajectory")
    order = spec["coordinate_order"]
    for q in (reference_q, actual_q):
        _require(q, len(reference_q), len(order))

    import mujoco as mj

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.model_appearance import document_from_dict
    from src.shared.python.model_appearance.defaults import default_document_dict

    if "NeckInputX" not in order:
        from src.shared.python.motion_matching.execution.golfer_reference_specs import (
            reference_spec,
        )

        # Display the legacy driver on the current rig with its neck at rest.
        driver = reference_spec("driver")
        neck = {"NeckInputX", "NeckInputY", "NeckInputZ"}
        if (
            set(order) != set(driver["coordinate_order"]) - neck
            or len(order) != len(set(order))
            or spec["club"]["name"] != driver["club"]["name"]
        ):
            raise ValueError("Expected the named flexible driver coordinates")
        spec = driver

    subject = dict(
        spec.get("subject", {}),
        body_visual_backend="skinned_cc0",
        hand_visual_backend="skinned_human",
    )
    appearance = dict(default_document_dict(), ball={"enabled": False})
    xml, _ = export_full_body_mjcf(
        json.dumps(dict(spec, subject=subject)).encode(),
        appearance=document_from_dict(appearance),
    )
    model = mj.MjModel.from_xml_string(xml)
    if not any(model.skin(i).name.startswith("body_skin_") for i in range(model.nskin)):
        raise ValueError("Missing skinned_cc0 body")
    data = mj.MjData(model)
    addresses = [model.joint(name).qposadr[0] for name in order]
    camera = mj.MjvCamera()
    camera.elevation, camera.distance = -6, 4.3
    data.qpos[addresses] = reference_q[indices[0]]
    mj.mj_forward(model, data)
    camera.lookat[:] = data.subtree_com[0]
    option = mj.MjvOption()
    model.geom_group[model.geom_bodyid == 0] = 5
    option.geomgroup[5] = 0
    with mj.Renderer(model, height=400, width=400) as renderer:

        def draw(q: Array) -> Array:
            data.qpos[addresses] = q
            mj.mj_forward(model, data)
            views = []
            for camera.azimuth in (0, 90):
                renderer.update_scene(data, camera=camera, scene_option=option)
                views.append(renderer.render().mean(axis=2))
            return np.vstack(views)

        panels = []
        for i in indices:
            target, actual = draw(reference_q[i]), draw(actual_q[i])
            panels.append(overlay(target, actual))
        return np.hstack(panels)


@dataclass
class Track:
    """World clubhead position/velocity, body markers and unwrapped joint angles."""

    time_s: Array
    head_m: Array
    velocity_m_s: Array
    markers_m: Array
    joints_rad: Array

    def validate(self, n: int, markers: int, joints: int) -> None:
        """Raise ValueError unless every history is finite with the given counts."""
        _require(self.time_s, n)
        _require(self.head_m, n, 3)
        _require(self.velocity_m_s, n, 3)
        _require(self.markers_m, n, markers, 3)
        _require(self.joints_rad, n, joints)


@dataclass
class Efforts:
    """Total applied and feedback efforts per actuator, with symmetric caps."""

    applied_nm: Array
    feedback_nm: Array
    caps_nm: Array

    def validate(self, n: int) -> None:
        """Raise ValueError unless n finite samples share one positive cap per axis."""
        axes = self.caps_nm.size
        _require(self.caps_nm, axes)
        _require(self.applied_nm, n, axes)
        _require(self.feedback_nm, n, axes)
        if np.any(self.caps_nm <= 0):
            raise ValueError("Expected positive actuator caps")


_LIMITS = dict(
    head_rms_mm=10,
    impact_error_pct=2,
    tangent_deg=3,
    marker_mm=15,
    joint_deg=5,
    grip_mm=3,
    torque_violations=0,
    rom_violations=0,
)


def _rms(values: Array) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _club_metrics(reference: Track, actual: Track, impact: int) -> dict[str, float]:
    v, w = reference.velocity_m_s, actual.velocity_m_s
    speed = np.linalg.norm(v, axis=1)
    fast = speed > 5
    if not np.any(fast) or speed[impact] <= 0:
        raise ValueError("No fast path or no impact speed")
    u = v[fast] / speed[fast, None]
    norm = np.linalg.norm(w[fast], axis=1, keepdims=True)
    direction = w[fast] / np.where(norm == 0, 1, norm)
    dot = np.sum(u * direction, axis=1)
    cross = np.linalg.norm(np.cross(u, direction), axis=1)
    angles = np.where(
        (dot == 0) & (cross == 0), 180.0, np.arctan2(cross, dot) / np.pi * 180
    )
    return dict(
        head_rms_mm=1000
        * _rms(np.linalg.norm(actual.head_m - reference.head_m, axis=1)),
        impact_error_pct=float(
            100 * abs(np.linalg.norm(w[impact]) - speed[impact]) / speed[impact]
        ),
        tangent_deg=float(angles.max()),
    )


def score_match(
    reference: Track,
    actual: Track,
    *,
    impact: int,
    grip_gap_m: Array,
    efforts: Efforts,
    rom_rad: Array,
    timings_s: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """Evaluate synchronized observations with per-axis bounds and wall/CPU pairs."""
    n = reference.time_s.size
    if reference.joints_rad.ndim != 2 or reference.markers_m.ndim != 3:
        raise ValueError("Expected joint and marker histories")
    joints = reference.joints_rad.shape[1]
    for track in (reference, actual):
        track.validate(n, reference.markers_m.shape[1], joints)
    if (
        type(impact) is not int
        or not 0 <= impact < n
        or not np.all(np.diff(reference.time_s) > 0)
        or not np.array_equal(reference.time_s, actual.time_s)
    ):
        raise ValueError("Expected synchronized frames and a valid impact index")
    _require(grip_gap_m, n)
    _require(rom_rad, joints, 2)
    efforts.validate(n)
    lower, upper = rom_rad.T
    if np.any(lower >= upper) or np.any(grip_gap_m < 0):
        raise ValueError("Invalid limits or grip separation")
    if not timings_s or not all(isinstance(k, str) and k.strip() for k in timings_s):
        raise ValueError("Provide named stage timings")
    times = np.asarray(list(timings_s.values()), dtype=float)
    _require(times, len(timings_s), 2)
    if np.any(times < 0):
        raise ValueError("Negative stage duration")

    with np.errstate(over="raise", invalid="raise"):
        angles = actual.joints_rad
        applied, feedback = efforts.applied_nm, efforts.feedback_nm
        metrics = _club_metrics(reference, actual, impact)
        metrics.update(
            marker_mm=float(
                1000
                * np.linalg.norm(actual.markers_m - reference.markers_m, axis=2).max()
            ),
            joint_deg=float(np.degrees(np.abs(angles - reference.joints_rad).max())),
            grip_mm=float(1000 * grip_gap_m.max()),
            torque_violations=int(np.count_nonzero(np.abs(applied) > efforts.caps_nm)),
            rom_violations=int(np.count_nonzero((angles < lower) | (angles > upper))),
        )
        fb, ff = _rms(feedback), _rms(applied - feedback)
    failures = [key for key, limit in _LIMITS.items() if metrics[key] > limit]
    return dict(
        **metrics,
        failures=failures,
        verdict="FAIL" if failures else "PASS",
        feedback_share=fb / (ff + fb) if ff + fb else 0.0,
        feedback_rms_nm=fb,
        feedforward_rms_nm=ff,
        timings_s={
            name: dict(wall=float(wall), cpu=float(cpu))
            for name, (wall, cpu) in timings_s.items()
        },
    )
