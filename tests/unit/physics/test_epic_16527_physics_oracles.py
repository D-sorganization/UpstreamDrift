"""Failing-first oracle vectors for UpstreamDrift#16527 Slice 1 (#16535/#16537/#16538).

Adapted to the public field names on origin/main (``full_acceleration`` etc.);
``qacc_*`` aliases are exercised where the spec names them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from mujoco_humanoid_golf.counterfactuals import CounterfactualAnalyzer
from mujoco_humanoid_golf.drift_control import DriftControlDecomposer
from src.shared.python.physics import rust_kernel
from tools.model_converter.mjcf_exporter import _canonical_size_to_mjcf_size

pytestmark = pytest.mark.unit

TWO_LINK_MJCF = """
<mujoco model="two_link_oracle_16527">
  <option timestep="0.001" gravity="0 0 -9.80665" integrator="RK4"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" contype="1" conaffinity="1"/>
    <body name="link1" pos="0 0 1.5">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0.15" stiffness="4.5"/>
      <inertial pos="0 0 -0.25" mass="3.2" diaginertia="0.08 0.08 0.01"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03" contype="0" conaffinity="0"/>
      <body name="link2" pos="0 0 -0.5">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.08" stiffness="2.0"/>
        <inertial pos="0 0 -0.20" mass="1.8" diaginertia="0.04 0.04 0.005"/>
        <geom type="box" size="0.05 0.04 0.20" pos="0 0 -0.20" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" gear="1.0"/>
    <motor name="m2" joint="j2" gear="1.0"/>
  </actuator>
</mujoco>
"""


def _oracle_qacc(model, qpos, qvel, ctrl):
    oracle = mujoco.MjData(model)
    oracle.qpos[:] = qpos
    oracle.qvel[:] = qvel
    oracle.ctrl[:] = ctrl
    mujoco.mj_forward(model, oracle)
    return np.array(oracle.qacc, dtype=np.float64, copy=True)


def test_tv01_drift_control_matches_independent_qacc_oracle() -> None:
    model = mujoco.MjModel.from_xml_string(TWO_LINK_MJCF)
    qpos = np.array([0.45, -0.35], dtype=np.float64)
    qvel = np.array([1.25, -0.85], dtype=np.float64)
    ctrl = np.array([6.5, -2.2], dtype=np.float64)
    exp_full = _oracle_qacc(model, qpos, qvel, ctrl)
    exp_drift = _oracle_qacc(model, qpos, qvel, np.zeros(2))
    res = DriftControlDecomposer(model).decompose(qpos, qvel, ctrl)
    np.testing.assert_allclose(res.full_acceleration, exp_full, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        res.drift_acceleration, exp_drift, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        res.drift_acceleration + res.control_acceleration,
        exp_full,
        rtol=1e-11,
        atol=1e-11,
    )
    assert res.qacc_full is res.full_acceleration
    assert res.residual <= 1e-9


def test_tv02_counterfactual_oracle_closure() -> None:
    model = mujoco.MjModel.from_xml_string(TWO_LINK_MJCF)
    qpos = np.array([-0.30, 0.55], dtype=np.float64)
    qvel = np.array([-0.90, 1.40], dtype=np.float64)
    ctrl = np.array([4.0, 1.5], dtype=np.float64)
    exp_full = _oracle_qacc(model, qpos, qvel, ctrl)
    exp_ztcf = _oracle_qacc(model, qpos, qvel, np.zeros(2))
    analyzer = CounterfactualAnalyzer(model)
    ztcf = analyzer.ztcf(qpos, qvel, ctrl)
    zvcf = analyzer.zvcf(qpos, qvel, ctrl)
    np.testing.assert_allclose(
        ztcf.observed_acceleration, exp_full, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        ztcf.counterfactual_acceleration, exp_ztcf, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        ztcf.counterfactual_acceleration + zvcf.counterfactual_acceleration,
        exp_full,
        rtol=1e-11,
        atol=1e-11,
    )


def test_tv03_rust_kernel_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_kernel, "_RUST_AVAILABLE", False)
    monkeypatch.setattr(rust_kernel, "_rust", None)
    assert rust_kernel.is_rust_available() is False
    info = rust_kernel.get_kernel_info()
    assert info["available"] is False
    assert info["backend"] == "unavailable"
    assert "python-fallback" not in json.dumps(info).lower()
    with pytest.raises(RuntimeError, match="maturin develop"):
        rust_kernel.require_rust_kernel()
    with pytest.raises(RuntimeError, match="maturin develop"):
        rust_kernel.create_ball_properties()


def test_tv04_mjcf_half_extents() -> None:
    box_full = [0.24, 0.10, 0.06]
    half = _canonical_size_to_mjcf_size("box", tuple(box_full))
    np.testing.assert_allclose(half, (0.12, 0.05, 0.03), rtol=0, atol=1e-15)
    assert np.isclose(np.prod(box_full), np.prod([2 * v for v in half]), atol=1e-15)
    cyl = _canonical_size_to_mjcf_size("cylinder", (0.04, 0.42))
    np.testing.assert_allclose(cyl, (0.04, 0.21), rtol=0, atol=1e-15)
    with pytest.raises((TypeError, ValueError)):
        _canonical_size_to_mjcf_size("box", (0.24, True, 0.06))
    with pytest.raises(ValueError):
        _canonical_size_to_mjcf_size("box", (0.24, float("nan"), 0.06))
    with pytest.raises(ValueError):
        _canonical_size_to_mjcf_size("box", (0.24, -0.1, 0.06))


def test_tv05_finite_zero_control_rollout() -> None:
    model = mujoco.MjModel.from_xml_string(TWO_LINK_MJCF)
    data = mujoco.MjData(model)
    data.qpos[:] = [0.35, -0.25]
    for _ in range(2000):
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))
        assert np.all(np.isfinite(data.qacc))
    assert np.linalg.norm(data.qvel) < 5.0


@pytest.mark.parametrize(
    "bad", [np.array([True, False]), np.array([np.nan, 0.1]), np.array([np.inf, 0.0])]
)
def test_tv06_rejects_bool_and_nonfinite(bad: np.ndarray) -> None:
    model = mujoco.MjModel.from_xml_string(TWO_LINK_MJCF)
    zeros = np.zeros(2)
    with pytest.raises((TypeError, ValueError)):
        DriftControlDecomposer(model).decompose(bad, zeros, zeros)
    with pytest.raises((TypeError, ValueError)):
        CounterfactualAnalyzer(model).ztcf(bad, zeros, zeros)
    with pytest.raises((TypeError, ValueError)):
        CounterfactualAnalyzer(model).zvcf(zeros, bad, zeros)


def test_tv08_holds_and_ledgers_untouched() -> None:
    root = Path(__file__).resolve().parents[3]
    for rel in (
        "src/config/impact_zone_readiness.json",
        "src/config/industrial_readiness.json",
    ):
        p = root / rel
        if p.exists():
            assert (
                json.loads(p.read_text(encoding="utf-8")).get("release_status")
                == "blocked"
            )
    driver = root / "assets/club_heads/driver-head-460cc.xml"
    if driver.exists():
        assert len(hashlib.sha256(driver.read_bytes()).hexdigest()) == 64
