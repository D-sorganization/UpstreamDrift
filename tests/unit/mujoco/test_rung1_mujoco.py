"""Rung 1 of the WP4 ladder measured on a real MuJoCo plant (#17956)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.escalation_ladder import (
    LadderValidationError,
    PassGates,
    evaluate_pass_gates,
)
from src.engines.physics_engines.mujoco.python.rung1_mujoco import run_rung1_id_ff

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit

DT = 0.002
_ARM = """
<mujoco>
  <worldbody>
    {floor}
    <body pos="0 0 1">
      <joint name="base" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.05" mass="2"/>
      <body>
        <joint name="elbow" type="hinge" axis="0 1 0" damping="0.1"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="1"/>
      </body>
    </body>
  </worldbody>
  {actuator}
</mujoco>
"""


def _model(floor: str = "", actuator: str = "") -> Any:
    return mujoco.MjModel.from_xml_string(_ARM.format(floor=floor, actuator=actuator))


def _reference(n_frames: int = 200) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_frames) * DT
    q = np.zeros((n_frames, 2))
    q[:, 1] = 0.4 * np.sin(2.0 * np.pi * t)
    return t, q


def _run(model: Any = None, **overrides: Any):
    t, q = _reference()
    kwargs: dict[str, Any] = {"timestamps_s": t, "q_ref": q, "root_dofs": ()}
    kwargs.update(overrides)
    return run_rung1_id_ff(_model() if model is None else model, **kwargs)


def test_fully_actuated_replay_tracks_and_passes_gates() -> None:
    out = _run()
    assert out.rung_id == "rung1_id_ff"
    assert out.tracking_rms_rad < 1e-6 * 0.4
    assert out.tau_ff_rms_nm > 0.1
    assert out.tau_fb_rms_nm == 0.0
    assert out.root_assist_n == 0.0
    assert out.contact_residual_n == 0.0
    assert evaluate_pass_gates(out, PassGates())


def test_energy_residual_is_small_against_the_work_exchanged() -> None:
    # Peak kinetic energy of the swung link is about 0.1 J; its potential swing ~1 J.
    assert _run().energy_drift_j < 0.05


def test_unactuated_root_gets_no_assist_so_the_base_falls_and_fails() -> None:
    out = _run(root_dofs=(0,))
    assert out.root_assist_n == 0.0
    assert out.tracking_rms_rad > 0.0
    assert not evaluate_pass_gates(out, PassGates())


def test_actuator_force_on_the_root_is_measured_as_assist() -> None:
    bias = (
        '<actuator><general joint="base" biastype="affine" biasprm="5 0 0"/></actuator>'
    )
    out = _run(_model(actuator=bias), root_dofs=(0,))
    assert out.root_assist_n == pytest.approx(5.0, rel=1e-9)
    assert not evaluate_pass_gates(out, PassGates())


def test_hidden_actuator_force_on_an_actuated_joint_is_refused() -> None:
    servo = '<actuator><position joint="elbow" kp="50"/></actuator>'
    with pytest.raises(LadderValidationError, match="actuator"):
        _run(_model(actuator=servo))


def test_replay_that_loses_reference_contact_reports_a_force_residual() -> None:
    model = _model(floor='<geom type="plane" size="1 1 0.1" pos="0 0 0.96"/>')
    t, q = _reference()
    q[:, 1] = 0.0
    q[:, 0] = -0.002 * np.sin(np.pi * t / t[-1]) ** 2
    out = run_rung1_id_ff(model, timestamps_s=t, q_ref=q, root_dofs=(0,))
    assert out.contact_residual_n > 0.0


def test_state_resets_per_call_and_caller_objects_are_untouched() -> None:
    model = _model()
    t, q = _reference()
    before = (model.opt.timestep, model.opt.enableflags, t.copy(), q.copy())
    first = run_rung1_id_ff(model, timestamps_s=t, q_ref=q, root_dofs=())
    second = run_rung1_id_ff(model, timestamps_s=t, q_ref=q, root_dofs=())
    assert first.tracking_rms_rad == second.tracking_rms_rad
    assert first.energy_drift_j == second.energy_drift_j
    assert (model.opt.timestep, model.opt.enableflags) == before[:2]
    assert np.array_equal(t, before[2]) and np.array_equal(q, before[3])


def _bad_inputs() -> list[dict[str, Any]]:
    t, q = _reference()
    nan_q = q.copy()
    nan_q[3, 1] = np.nan
    return [
        {"timestamps_s": t[::-1]},
        {"timestamps_s": np.r_[t[:-1], t[-1] + DT]},
        {"timestamps_s": t[:2], "q_ref": q[:2]},
        {"timestamps_s": np.r_[t[:-1], np.inf]},
        {"timestamps_s": list(t)},
        {"q_ref": nan_q},
        {"q_ref": q[:, :1]},
        {"q_ref": q.astype(bool)},
        {"root_dofs": (2,)},
        {"root_dofs": (-1,)},
        {"root_dofs": (True,)},
        {"root_dofs": (0, 0)},
        {"root_dofs": (0, 1)},
        {"root_dofs": [0]},
    ]


@pytest.mark.parametrize("overrides", _bad_inputs())
def test_invalid_inputs_are_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(LadderValidationError):
        _run(**overrides)


def test_non_model_and_quaternion_joints_are_refused() -> None:
    free = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/><geom size='0.1'/></body>"
        "</worldbody></mujoco>"
    )
    for model in (object(), free):
        with pytest.raises(LadderValidationError):
            _run(model)


def test_divergent_replay_is_refused_not_scored() -> None:
    t, q = _reference()
    q[100:, 1] = 1e12
    with pytest.raises(LadderValidationError, match="diverged"):
        _run(q_ref=q)
