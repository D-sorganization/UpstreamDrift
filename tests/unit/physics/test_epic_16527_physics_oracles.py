"""Failing-first oracle vectors for UpstreamDrift#16527 Slice 1 (#16535/#16537/#16538).

Adapted to the public field names on origin/main (``full_acceleration`` etc.);
``qacc_*`` aliases are exercised where the spec names them.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from mujoco_humanoid_golf.counterfactuals import CounterfactualAnalyzer
from mujoco_humanoid_golf.drift_control import DriftControlDecomposer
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


def test_tv03_rust_kernel_fails_closed() -> None:
    # Real no-wheel path: a fresh interpreter whose import system raises
    # ImportError for ``upstream_physics`` (no module-state monkeypatching,
    # so the genuine import-failure branch in ``rust_kernel`` executes).
    root = Path(__file__).resolve().parents[3]
    script = (
        "import json, sys\n"
        "class _Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'upstream_physics':\n"
        "            raise ImportError('blocked: no wheel in test subprocess')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "from src.shared.python.physics import rust_kernel\n"
        "info = rust_kernel.get_kernel_info()\n"
        "errors = []\n"
        "for fn in (rust_kernel.require_rust_kernel, rust_kernel.create_ball_properties):\n"
        "    try:\n"
        "        fn()\n"
        "        errors.append('no-raise')\n"
        "    except RuntimeError as exc:\n"
        "        errors.append(str(exc))\n"
        "print(json.dumps({'info': info, 'available': rust_kernel.is_rust_available(),"
        " 'errors': errors}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["available"] is False
    assert payload["info"]["available"] is False
    assert payload["info"]["backend"] == "unavailable"
    assert "python-fallback" not in json.dumps(payload["info"]).lower()
    assert len(payload["errors"]) == 2
    assert all("maturin develop" in e for e in payload["errors"])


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
    with pytest.raises(TypeError):
        _canonical_size_to_mjcf_size(None, (0.24, 0.1, 0.06))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _canonical_size_to_mjcf_size("torus", (0.24, 0.1))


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
        # Fail closed: a missing held ledger must fail, never pass vacuously.
        assert p.exists(), f"held ledger missing: {rel}"
        assert (
            json.loads(p.read_text(encoding="utf-8")).get("release_status") == "blocked"
        )
    driver = root / "assets/club_heads/driver-head-460cc.xml"
    assert driver.exists(), "canonical driver-head asset missing"
    # Pinned hash of the canonical driver-head asset at this slice's head;
    # any content change must update this pin deliberately (#16527).
    assert hashlib.sha256(driver.read_bytes()).hexdigest() == (
        "befb930837e6ff7759201d64619606e11713305fdae9cc51cc57682b143cc110"
    )


POSITION_SERVO_MJCF = """
<mujoco model="position_servo_oracle_16527">
  <option timestep="0.001" gravity="0 0 -9.80665" integrator="RK4"/>
  <worldbody>
    <body name="link" pos="0 0 1.0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
      <inertial pos="0 0 -0.3" mass="1.5" diaginertia="0.05 0.05 0.005"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.6" size="0.03" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="hinge" kp="25.0" kv="1.5"/>
  </actuator>
</mujoco>
"""


def _zero_actuation_qacc(model, qpos, qvel):
    """Independent oracle: applied actuator torque disabled, not ctrl=0."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    saved = model.opt.disableflags
    model.opt.disableflags = saved | mujoco.mjtDisableBit.mjDSBL_ACTUATION
    try:
        mujoco.mj_forward(model, data)
    finally:
        model.opt.disableflags = saved
    return np.array(data.qacc, dtype=np.float64, copy=True), data


def test_tv10_ztcf_zeroes_position_servo_torque_not_just_ctrl() -> None:
    # SPEC section 4: ZTCF sets applied torque to zero. A position servo
    # (kp>0) applies kp*(ctrl-q) even at ctrl=0, so ctrl=0 is not zero
    # torque when q != 0; the drift must disable actuation explicitly.
    model = mujoco.MjModel.from_xml_string(POSITION_SERVO_MJCF)
    qpos = np.array([0.7], dtype=np.float64)
    qvel = np.array([0.4], dtype=np.float64)
    ctrl = np.array([0.0], dtype=np.float64)
    exp_drift, servo_data = _zero_actuation_qacc(model, qpos, qvel)
    assert abs(servo_data.qfrc_actuator[0]) < 1e-12
    ctrl_zero = _oracle_qacc(model, qpos, qvel, ctrl)
    assert not np.allclose(ctrl_zero, exp_drift, atol=1e-9), (
        "fixture must distinguish ctrl=0 from disabled actuation"
    )
    ztcf = CounterfactualAnalyzer(model).ztcf(qpos, qvel, ctrl)
    np.testing.assert_allclose(
        ztcf.counterfactual_acceleration, exp_drift, rtol=1e-11, atol=1e-11
    )
    # The velocity-effect path (zero-velocity zero-torque) is also
    # zero-torque: both its legs disable actuation.
    exp_obs, _ = _zero_actuation_qacc(model, qpos, qvel)
    exp_rest, _ = _zero_actuation_qacc(model, qpos, np.zeros(1))
    zvzt = CounterfactualAnalyzer(model).zero_velocity_zero_torque(qpos, qvel)
    np.testing.assert_allclose(
        zvzt.observed_acceleration, exp_obs, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        zvzt.counterfactual_acceleration, exp_rest, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        zvzt.velocity_attributed_effect, exp_obs - exp_rest, rtol=1e-11, atol=1e-11
    )
    # Drift-control decomposition shares the ZTCF drift definition.
    drift = DriftControlDecomposer(model).decompose(qpos, qvel, ctrl)
    np.testing.assert_allclose(
        drift.drift_acceleration, exp_drift, rtol=1e-11, atol=1e-11
    )


def test_tv11_engine_ztcf_zeroes_position_servo_torque() -> None:
    # Same SPEC section 4 defect on the engine paths: MuJoCoPhysicsEngine
    # ZTCF / gravity-only / affine drift loaded ctrl=0, which still applies
    # position-servo torque (kp>0, q!=0). Zero torque means disabled
    # actuation, matching the independent oracle TV10 uses.
    from mujoco_humanoid_golf.physics_engine import MuJoCoPhysicsEngine

    engine = MuJoCoPhysicsEngine()
    engine.load_from_string(POSITION_SERVO_MJCF)
    model = mujoco.MjModel.from_xml_string(POSITION_SERVO_MJCF)
    qpos = np.array([0.7], dtype=np.float64)
    qvel = np.array([0.4], dtype=np.float64)
    exp_drift, _ = _zero_actuation_qacc(model, qpos, qvel)
    exp_rest, _ = _zero_actuation_qacc(model, qpos, np.zeros(1))
    np.testing.assert_allclose(
        engine.compute_ztcf(qpos, qvel), exp_drift, rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        engine.compute_gravity_only_acceleration(qpos), exp_rest, rtol=1e-11, atol=1e-11
    )
    engine.set_state(qpos, qvel)
    np.testing.assert_allclose(
        engine.compute_affine_drift(), exp_drift, rtol=1e-11, atol=1e-11
    )


@pytest.mark.parametrize(
    "bad", [["0.1", "0.2"], [b"0.1", b"0.2"], np.array(["0.1", "0.2"])]
)
def test_tv12_rejects_string_vectors_before_coercion(bad: object) -> None:
    # DbC-16527-01: numeric-looking strings must not silently coerce to
    # float64; the strict vector helper rejects non-numeric dtypes outright.
    from src.shared.python.engine_core.mujoco_compat import (
        require_strict_float64_vector,
    )

    with pytest.raises(TypeError):
        require_strict_float64_vector(bad, "qpos", length=2)


def test_tv09_forward_acceleration_has_no_dead_actuation_param() -> None:
    # Review of #16682: ``include_actuation`` was accepted then discarded;
    # actuation is selected by the loaded ``ctrl`` vector alone.
    params = inspect.signature(CounterfactualAnalyzer._forward_acceleration).parameters
    assert "include_actuation" not in params
