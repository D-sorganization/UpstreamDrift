"""The recorder and orchestrator publish ``zvcf/2`` or nothing (#16152, ADR-0062).

``M^-1 tau`` omits the constraint projector, so it is not ZVCF on a constrained
plant. D5 makes callers read the adapter capability first and forbids falling
back to ``M^-1 tau`` or zeros.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.api.services.simulation_data_utils import perform_simulation_analysis
from src.engines.physics_engines.pendulum.python.pendulum_physics_engine import (
    PendulumPhysicsEngine,
)
from src.shared.python.analysis.orchestrator import (
    AnalysisOrchestrator,
    supported_counterfactual_kinds,
)
from src.shared.python.dashboard.recorder import GenericPhysicsRecorder
from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    UnsupportedCounterfactualError,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

TAU = np.array([0.8, -0.3])
FRAMES = 4

WELDED_ARMS = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.001" solver="Newton"/>
  <worldbody>
    <body name="a"><joint name="ja" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.02" mass="1.0"
            contype="0" conaffinity="0"/></body>
    <body name="b"><joint name="jb" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.02" mass="3.0"
            contype="0" conaffinity="0"/></body>
  </worldbody>
  <equality><joint joint1="ja" joint2="jb"/></equality>
  <actuator><motor joint="ja"/><motor joint="jb"/></actuator>
</mujoco>
"""


class _UnsupportedPendulum(PendulumPhysicsEngine):
    """A plant whose adapter cannot certify a counterfactual."""

    def counterfactual_capability(self) -> AdapterCapability:
        """Declare no certified operator."""
        return AdapterCapability.UNSUPPORTED


class _BranchChangingPendulum(PendulumPhysicsEngine):
    """A plant that certifies ``zvcf/2`` on its first evaluation only."""

    calls = 0

    def compute_zvcf_v2(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        """Refuse every evaluation after the first."""
        self.calls += 1
        if self.calls > 1:
            raise UnsupportedCounterfactualError("constraint branch changed")
        return super().compute_zvcf_v2(q, v, tau)


def _record(engine: Any, **config: bool) -> GenericPhysicsRecorder:
    recorder = GenericPhysicsRecorder(engine)
    recorder.set_analysis_config(config)
    recorder.start()
    for _ in range(FRAMES):
        engine.set_control(TAU.copy())
        engine.step(0.001)
        recorder.record_step(TAU.copy())
    recorder.stop()
    return recorder


def test_constrained_plant_publishes_the_projected_control_component() -> None:
    """On coupled arms both paths record ``zvcf/2``, not ``M^-1 tau``."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import (
        MuJoCoPhysicsEngine,
    )

    engine = MuJoCoPhysicsEngine()
    engine.load_from_string(WELDED_ARMS)
    recorder = _record(engine, zvcf=True)
    _, q = recorder.get_time_series("joint_positions")
    _, v = recorder.get_time_series("joint_velocities")
    expected = np.array(
        [engine.compute_zvcf_v2(qi, vi, TAU) for qi, vi in zip(q, v, strict=True)]
    )
    unprojected = engine.compute_control_acceleration_at_state(q[0], TAU)
    assert np.abs(expected[0] - unprojected).max() > 1.0

    _, realtime = recorder.get_time_series("zvcf_accel")
    recorder.compute_analysis_post_hoc()
    _, post_hoc = recorder.get_counterfactual_series("zvcf")
    np.testing.assert_allclose(realtime, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(post_hoc, expected, rtol=1e-9, atol=1e-9)


def test_unsupported_engine_is_not_offered_zvcf() -> None:
    """The capability gates ``zvcf`` alone; the other kinds stay available."""
    kinds = supported_counterfactual_kinds(_UnsupportedPendulum())
    assert "zvcf" not in kinds
    assert {"ztcf", "drift", "control"} <= set(kinds)


@pytest.mark.parametrize("engine_cls", [_UnsupportedPendulum, _BranchChangingPendulum])
def test_refused_zvcf_is_withheld_with_a_reason(
    engine_cls: type[PendulumPhysicsEngine],
) -> None:
    """One refused frame withholds the series; ZTCF is still published."""
    recorder = _record(engine_cls(), zvcf=True, ztcf=True)

    assert recorder.get_time_series("zvcf_accel")[1].size == 0
    assert recorder.get_time_series("ztcf_accel")[1].shape == (FRAMES, 2)
    results = perform_simulation_analysis(recorder, {"zvcf": True, "ztcf": True})
    assert "zvcf_acceleration" not in results
    assert results["_status"] == "partial"
    assert results["_channel_status"]["zvcf_acceleration"].startswith("unavailable: ")

    orchestrator = AnalysisOrchestrator(recorder)
    with pytest.raises(UnsupportedCounterfactualError):
        orchestrator.compute_counterfactual("zvcf")
    assert len(orchestrator.compute_counterfactual("ztcf").values) == FRAMES


def test_reconfiguring_or_resetting_never_republishes_zeros() -> None:
    """Toggling the config keeps a refusal; a reset starts a clean recording."""
    recorder = _record(_UnsupportedPendulum(), zvcf=True)
    recorder.set_analysis_config({"zvcf": True})
    assert recorder.get_time_series("zvcf_accel")[1].size == 0
    recorder.reset()
    assert recorder.zvcf_refusal is None


@pytest.mark.parametrize("key", ["zvcf"])
def test_frames_recorded_before_zvcf_was_enabled_have_no_value(key: str) -> None:
    """A frame with no computed ``zvcf/2`` reads as NaN, never as 0.0 (#17112)."""
    engine = PendulumPhysicsEngine()
    recorder = GenericPhysicsRecorder(engine)
    recorder.start()
    for frame in range(FRAMES):
        if frame == 2:
            recorder.set_analysis_config({key: True})
        engine.set_control(TAU.copy())
        engine.step(0.001)
        recorder.record_step(TAU.copy())
    recorder.stop()
    _, series = recorder.get_time_series("zvcf_accel")
    assert np.isnan(series[:2]).all()
    assert np.isfinite(series[2:]).all()
