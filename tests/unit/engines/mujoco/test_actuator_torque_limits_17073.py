"""Every shipped swing actuator must apply a physiological torque in N·m.

Issue #17073 (Expert Panel audit UD-C-03): the MJCF swing models declared
``<motor ... gear="100" ctrlrange="-100 100">``-style actuators, so MuJoCo
applied ``gear * ctrl`` up to 10,000 N·m at a joint the documentation
describes as a 100 N·m spine motor. A motor's joint torque is
``gear * ctrl`` bounded by ``ctrlrange``, so the gear must be 1 for a
``ctrlrange`` written in N·m, and the applied torque must stay within human
strength (500 N·m covers the strongest documented joint, the 150 N·m spine
motor of the advanced model).

The documented upper-body and full-body limits in
``src/engines/physics_engines/mujoco/docs/GOLF_SWING_MODELS.md`` are pinned
by name here so the documentation cannot drift from the compiled models.
"""

from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco._golf_swing_advanced_xml import (  # noqa: E402
    ADVANCED_BIOMECHANICAL_GOLF_SWING_XML,
)
from src.engines.physics_engines.mujoco._golf_swing_full_body_xml import (  # noqa: E402
    FULL_BODY_GOLF_SWING_XML,
)
from src.engines.physics_engines.mujoco._golf_swing_upper_body_xml import (  # noqa: E402
    UPPER_BODY_GOLF_SWING_XML,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.models_advanced import (  # noqa: E402
    ADVANCED_BIOMECHANICAL_GOLF_SWING_XML as HUMAN_OID_ADVANCED_XML,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.models_swing import (  # noqa: E402
    FULL_BODY_GOLF_SWING_XML as HUMAN_OID_FULL_BODY_XML,
    UPPER_BODY_GOLF_SWING_XML as HUMAN_OID_UPPER_BODY_XML,
)

pytestmark = pytest.mark.unit

#: Ceiling for any single actuator torque [N·m]; the strongest documented
#: joint (advanced-model spine motor) is 150 N·m.
MAX_ACTUATOR_TORQUE_NM = 500.0

_VARIANTS = [
    ("registered/upper_body", UPPER_BODY_GOLF_SWING_XML),
    ("registered/full_body", FULL_BODY_GOLF_SWING_XML),
    ("registered/advanced", ADVANCED_BIOMECHANICAL_GOLF_SWING_XML),
    ("humanoid_golf/upper_body", HUMAN_OID_UPPER_BODY_XML),
    ("humanoid_golf/full_body", HUMAN_OID_FULL_BODY_XML),
    ("humanoid_golf/advanced", HUMAN_OID_ADVANCED_XML),
]

#: Actuator torques documented in GOLF_SWING_MODELS.md for the upper body.
_DOCUMENTED_UPPER_BODY_NM = {
    "spine_rotation_motor": 100.0,
    "left_shoulder_swing_motor": 80.0,
    "left_shoulder_lift_motor": 80.0,
    "left_elbow_motor": 60.0,
    "left_wrist_motor": 30.0,
    "right_shoulder_swing_motor": 80.0,
    "right_shoulder_lift_motor": 80.0,
    "right_elbow_motor": 60.0,
    "right_wrist_motor": 30.0,
    "club_wrist_motor": 20.0,
}

#: Additional actuators documented for the full body (legs, torso).
_DOCUMENTED_FULL_BODY_NM = {
    "left_ankle_motor": 40.0,
    "left_knee_motor": 120.0,
    "right_ankle_motor": 40.0,
    "right_knee_motor": 120.0,
    "spine_bend_motor": 100.0,
    "spine_rotation_motor": 100.0,
}


def _compiled_torques(xml: str) -> dict[str, float]:
    """Return the maximum applied torque [N·m] of every actuator by name."""
    model = mujoco.MjModel.from_xml_string(xml)
    torques: dict[str, float] = {}
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        gear = float(abs(model.actuator_gear[i, 0]))
        ctrl = float(max(abs(v) for v in model.actuator_ctrlrange[i]))
        torques[name or f"actuator{i}"] = gear * ctrl
    return torques


@pytest.mark.parametrize(("name", "xml"), _VARIANTS)
def test_unit_gear_on_every_actuator(name: str, xml: str) -> None:
    model = mujoco.MjModel.from_xml_string(xml)
    gears = [float(model.actuator_gear[i, 0]) for i in range(model.nu)]
    assert gears, f"{name}: model has no actuators"
    assert all(gear == 1.0 for gear in gears), (
        f"{name}: gear must be 1 so ctrlrange is a torque in N·m, got {gears}"
    )


@pytest.mark.parametrize(("name", "xml"), _VARIANTS)
def test_applied_torque_is_physiological(name: str, xml: str) -> None:
    torques = _compiled_torques(xml)
    over = {n: t for n, t in torques.items() if t > MAX_ACTUATOR_TORQUE_NM}
    assert not over, f"{name}: actuator torque above {MAX_ACTUATOR_TORQUE_NM}: {over}"


def test_upper_body_documentation_matches_compiled_limits() -> None:
    torques = _compiled_torques(UPPER_BODY_GOLF_SWING_XML)
    for actuator, documented in _DOCUMENTED_UPPER_BODY_NM.items():
        assert torques[actuator] == pytest.approx(documented), actuator


def test_full_body_documentation_matches_compiled_limits() -> None:
    torques = _compiled_torques(FULL_BODY_GOLF_SWING_XML)
    for actuator, documented in _DOCUMENTED_FULL_BODY_NM.items():
        assert torques[actuator] == pytest.approx(documented), actuator
