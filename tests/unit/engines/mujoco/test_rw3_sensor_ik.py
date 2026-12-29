"""Twelve invented RW3 sensors on a free base and eleven hinged children."""

from typing import Any

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.rw3_sensor_ik import RW3SensorIK
from src.shared.python.motion_pipeline.contracts import Marker, MarkerFrame
from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory

pytestmark = pytest.mark.unit
DRIVER_BODIES = {
    "Club": "Clubface Vector",
    "Head": "Head",
    "LFoot": "calcn_l",
    "LHand": "LHandBody",
    "LShin": "tibia_l",
    "LUprArm": "LUpperArm",
    "Pelvis": "LowerTorso",
    "RFoot": "calcn_r",
    "RHand": "RHandStandoff",
    "RShin": "tibia_r",
    "RUprArm": "RUpperArm",
    "UprBody": "COMRod",
}
NAMES = {name: f"link{i}" for i, name in enumerate(DRIVER_BODIES)}


def _fixture() -> tuple[mj.MjModel, RW3Trajectory, dict[str, np.ndarray]]:
    children = "".join(
        f'<body name="link{i}" pos="0 {i / 20} 0"><joint/><geom size=".01"/></body>'
        for i in range(1, 12)
    )
    m = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="link0" pos=".1 0 0"><freejoint/>'
        f'<geom size=".01"/>{children}</body></worldbody></mujoco>'
    )
    markers, rotations, cov = {}, {}, {}
    for i, name in enumerate(NAMES):
        markers[name] = Marker(name=name, x=0.13, y=i / 20, z=0.02)
        rotations[name] = Rotation.from_euler("X", i / 10).as_matrix().tolist()
        lower = np.diag([0.01, 0.02, 0.03, 0.1, 0.2, 0.3])
        lower[3, 1] = 0.04
        cov[name] = (i + 1) * lower @ lower.T
    stream = RW3Trajectory(
        id="test",
        rate_hz=100,
        declared_samples=1,
        frames=[MarkerFrame(timestamp=0, markers=markers)],
        rotations=[rotations],
        neutral_frame=None,
        sensor_frames={},
    )
    return m, stream, cov


def test_calibrated_offset_rotates_and_landmarks_never_add_rows() -> None:
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, dict(reversed(NAMES.items())), m.qpos0, s, 0)
    neutral = ik.linearize(m.qpos0, s, 0, cov)
    np.testing.assert_allclose(neutral.residual, 0, atol=1e-14)
    with np.errstate(over="ignore"), pytest.raises(ValueError):
        neutral.reproject("RHand", np.full(3, np.finfo(float).max))
    q = m.qpos0.copy()
    q[7] = np.pi / 2
    fit = ik.linearize(q, s, 0, cov)
    np.testing.assert_allclose(fit.positions_m[1], [0.1, 0.08, 0.02], atol=1e-14)
    for name in ("MCa", "MCb", "WRa", "WRb"):
        s.frames[0].markers[name] = Marker(name=name, x=50, y=0, z=3)
    again = ik.linearize(q, s, 0, dict(reversed(cov.items())))
    assert fit.residual.shape == (72,) and fit.jacobian.shape == (72, m.nv)
    np.testing.assert_array_equal(again.residual, fit.residual)
    np.testing.assert_array_equal(again.jacobian, fit.jacobian)
    with pytest.raises(ValueError):
        RW3SensorIK(m, {**NAMES, "MCa": "link1"}, q, s, 0)


@pytest.mark.parametrize("angle", [1e-11, 0.7, -np.pi + 4e-7])
def test_right_jacobian_and_huber_derivative(angle: float) -> None:
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    q = m.qpos0.copy()
    q[7:] = angle
    if angle == 0.7:
        mj.mj_integratePos(m, q, np.linspace(-0.3, 0.05, m.nv), 0.2)
    fit = ik.linearize(q, s, 0, cov)
    white = [
        np.linalg.solve(np.linalg.cholesky(c), e)
        for c, e in zip(cov.values(), fit.twist, strict=True)
    ]
    d = np.linalg.norm(white, axis=1)
    assert 0.5 * fit.residual @ fit.residual == pytest.approx(
        np.where(d <= 1, 0.5 * d * d, d - 0.5).sum()
    )
    h = min(np.cbrt(np.finfo(float).eps), (np.pi - abs(angle)) / 4)

    def displaced(step: np.ndarray) -> np.ndarray:
        shifted = q.copy()
        mj.mj_integratePos(m, shifted, step, h)
        return ik.linearize(shifted, s, 0, cov).residual

    fd = np.column_stack(
        [(displaced(v) - displaced(-v)) / (2 * h) for v in np.eye(m.nv)]
    )
    cond = max(np.linalg.cond(c) for c in cov.values())
    tol = 30 * (h * h + np.finfo(float).eps / h) * np.sqrt(cond)
    error = np.linalg.norm(fit.jacobian - fd, axis=0)
    assert np.all(error < tol * np.maximum(1, np.linalg.norm(fd, axis=0)))


def test_invalid_samples() -> None:
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    with pytest.raises(ValueError):
        ik.linearize(m.qpos0, s, -1, cov)
    for bad in (-1.0, True):
        broken = s.model_copy(deep=True)
        broken.rotations[0]["Head"][0][0] = bad
        with pytest.raises(ValueError):
            ik.linearize(m.qpos0, broken, 0, cov)
    s.frames[0].markers["LFoot"].occluded = True
    with pytest.raises(ValueError):
        ik.linearize(m.qpos0, s, 0, cov)
    s.frames[0].markers["LFoot"].occluded = False
    del s.rotations[0]["Head"]
    with pytest.raises(ValueError):
        ik.linearize(m.qpos0, s, 0, cov)


def test_recover_known_static_pose_with_rotated_body_mounts() -> None:
    m, s, cov = _fixture()
    known = m.qpos0.copy()
    mj.mj_integratePos(m, known, np.linspace(-0.4, 0.6, m.nv), 0.5)
    ik = RW3SensorIK(m, NAMES, known, s, 0)
    q = m.qpos0.copy()
    for _ in range(8):
        fit = ik.linearize(q, s, 0, cov, huber_delta=2)
        step = np.linalg.lstsq(fit.jacobian, -fit.residual, rcond=None)[0]
        scale = 0.1 / max(0.1, float(np.max(abs(step))))
        mj.mj_integratePos(m, q, step, scale)
    np.testing.assert_allclose(q, known, atol=1e-10, rtol=0)
    fit = ik.linearize(q, s, 0, cov)
    np.testing.assert_allclose(
        fit.reproject("Club", np.array([0.03, 0, 0])), [0.16, 0, 0.02], atol=1e-12
    )


def test_half_turn_is_finite_on_selected_branch() -> None:
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    q = m.qpos0.copy()
    q[7:] = np.pi
    fit = ik.linearize(q, s, 0, cov)
    np.testing.assert_allclose(np.linalg.norm(fit.twist[1:, 3:], axis=1), np.pi)
    assert np.isfinite(fit.jacobian).all()


def test_derived_landmark_cannot_replace_missing_sensor() -> None:
    m, s, _ = _fixture()
    mapping = NAMES.copy()
    mapping["MCa"] = mapping.pop("RHand")
    s.rotations[0]["MCa"] = s.rotations[0].pop("RHand")
    s.frames[0].markers["MCa"] = Marker(name="MCa", x=0, y=0, z=0)
    with pytest.raises(ValueError):
        RW3SensorIK(m, mapping, m.qpos0, s, 0)


def test_native_separated_driver_has_twelve_distinct_moving_sites() -> None:
    import json
    from pathlib import Path

    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )
    from src.shared.python.motion_matching.full_body_v2 import separate_v2_hands

    root = Path(__file__).resolve().parents[4]
    path = (
        root / "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
    )
    spec = separate_v2_hands(json.loads(path.read_text(encoding="utf-8")))
    model = NativeMujocoFullBodyModel(json.dumps(spec).encode()).model
    bodies = {
        model.body(i).name.split("/")[-1]: model.body(i).name
        for i in range(model.nbody)
    }
    mapping = {n: bodies[b] for n, b in DRIVER_BODIES.items()}
    _, s, cov = _fixture()
    ik = RW3SensorIK(model, mapping, model.qpos0, s, 0)
    fit = ik.linearize(model.qpos0, s, 0, cov)
    np.testing.assert_allclose(fit.residual, 0, atol=1e-12)
    assert len(set(mapping.values())) == 12
    assert np.all(np.linalg.norm(fit.jacobian, axis=1) > 0)


def test_extreme_huber_preserves_cost_and_finite_derivative() -> None:
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    q = m.qpos0.copy()
    q[0] = 1e18
    with np.errstate(all="raise"):
        fit = ik.linearize(q, s, 0, cov, huber_delta=1e-310)
    expected = 1e-290 / np.sqrt(np.arange(1, 13))
    np.testing.assert_allclose(
        (fit.residual.reshape(12, 6) ** 2).sum(axis=1) / 2, expected, rtol=1e-12
    )
    assert np.isfinite(fit.jacobian).all()


def test_array_and_parameter_contracts() -> None:
    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    for block in (np.eye(3), -np.eye(6), np.diag([1e-21] + [1.0] * 5)):
        with pytest.raises(ValueError):
            ik.linearize(m.qpos0, s, 0, dict(cov, Head=block))
    for q in (np.zeros(m.nq), np.full(m.nq, np.nan)):
        with pytest.raises(ValueError):
            ik.linearize(q, s, 0, cov)
    for dtype in (bool, object):
        with pytest.raises(ValueError, match="numeric|Boolean"):
            ik.linearize(m.qpos0.astype(dtype), s, 0, cov)
    for delta in (True, 0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            ik.linearize(m.qpos0, s, 0, cov, huber_delta=delta)
    invalid: Any = list(cov)
    with pytest.raises(ValueError):
        ik.linearize(m.qpos0, s, 0, invalid)
    with pytest.raises(ValueError):
        RW3SensorIK(m, invalid, m.qpos0, s, 0)
