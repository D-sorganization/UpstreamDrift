"""Example 04: Cross-Engine Inverse Dynamics.

Cross-engine inverse-dynamics (RNEA) check on a shared two-link model using
only UpstreamDrift's **base** dependency set: the pure-Python pendulum engine
(``DoublePendulumDynamics``) and MuJoCo (a core dependency, so present in a
zero-extras install).

Unlike examples 01-03 this script does not add the repository root to
``sys.path``: it must run against an *installed* package, which makes it the
payload of the zero-extras container smoke test
(``tests/docker/test_zero_extras_example_container.py``).

Both engines receive the same parameters and ``(q, v, a)`` state; their joint
torques must agree to ``TORQUE_TOLERANCE_NM``.

Design by Contract:
    Preconditions: two-entry states, parameters read from the public model.
    Postconditions: returned torques are finite with the model's shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.engines.pendulum_models.python.double_pendulum_model.physics.double_pendulum import (
    DoublePendulumDynamics,
    DoublePendulumState,
)
from src.shared.python.core.contracts import (
    check_finite,
    postcondition,
    precondition,
)
from src.shared.python.engine_core.cross_engine_validator import CrossEngineValidator
from src.shared.python.engine_core.engine_availability import MUJOCO_AVAILABLE

# Tight enough to catch a sign or frame error, loose enough for floating point.
TORQUE_TOLERANCE_NM = 1e-9

# Deterministic states: (theta1, theta2, omega1, omega2, acc1, acc2).
STATES: tuple[tuple[float, float, float, float, float, float], ...] = (
    (0.30, -0.20, 0.40, -0.10, 1.00, -2.00),
    (-0.75, 0.55, -1.20, 0.80, -3.00, 1.50),
    (1.10, 1.35, 2.00, -2.50, 4.00, 0.75),
)


@dataclass(frozen=True)
class MuJoCoDoublePendulum:
    """MuJoCo model/data pair mirroring the pure-Python two-link chain."""

    model: Any
    data: Any


@precondition(lambda dynamics: dynamics is not None, "dynamics model is required")
def build_mujoco_double_pendulum(
    dynamics: DoublePendulumDynamics,
) -> MuJoCoDoublePendulum | None:
    """Build the MuJoCo twin of ``dynamics``, or return None when MuJoCo is absent.

    The model reuses the pendulum engine's public parameters, so the two
    engines can only disagree because of their algorithms, not their inputs.
    """
    if not MUJOCO_AVAILABLE:
        return None

    import mujoco

    parameters = dynamics.parameters
    upper = parameters.upper_segment
    lower = parameters.lower_segment
    upper_com_inertia = (
        upper.inertia_about_proximal_joint
        - upper.mass_kg * upper.center_of_mass_distance**2
    )
    lower_com_inertia = (
        lower.inertia_about_proximal_joint
        - lower.total_mass * lower.center_of_mass_distance**2
    )
    assert upper_com_inertia > 0.0, "upper segment COM inertia must be positive"
    assert lower_com_inertia > 0.0, "lower segment COM inertia must be positive"

    xml = f"""
    <mujoco model="cross_engine_double_pendulum">
      <compiler angle="radian" autolimits="true"/>
      <option gravity="0 0 -{parameters.projected_gravity}" timestep="0.001"/>
      <worldbody>
        <body name="upper" pos="0 0 0">
          <joint name="shoulder" type="hinge" axis="0 1 0"
                 damping="{parameters.damping_shoulder}"/>
          <inertial pos="0 0 -{upper.center_of_mass_distance}"
                    mass="{upper.mass_kg}"
                    diaginertia="{upper_com_inertia} {upper_com_inertia} {upper_com_inertia}"/>
          <body name="lower" pos="0 0 -{upper.length_m}">
            <joint name="wrist" type="hinge" axis="0 1 0"
                   damping="{parameters.damping_wrist}"/>
            <inertial pos="0 0 -{lower.center_of_mass_distance}"
                      mass="{lower.total_mass}"
                      diaginertia="{lower_com_inertia} {lower_com_inertia} {lower_com_inertia}"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    return MuJoCoDoublePendulum(model=model, data=mujoco.MjData(model))


@precondition(
    lambda dynamics, state, qacc: np.shape(qacc) == (2,),
    "qacc must have shape (2,)",
)
@postcondition(check_finite, "Inverse dynamics torques must be finite")
def pendulum_inverse_dynamics(
    dynamics: DoublePendulumDynamics,
    state: DoublePendulumState,
    qacc: np.ndarray,
) -> np.ndarray:
    """Return joint torques from the pure-Python pendulum engine."""
    tau = dynamics.inverse_dynamics(state, (float(qacc[0]), float(qacc[1])))
    result = np.asarray(tau, dtype=float)
    assert result.shape == (2,), "pendulum engine must return two torques"
    return result


@precondition(
    lambda twin, state, qacc: np.shape(qacc) == (2,),
    "qacc must have shape (2,)",
)
@postcondition(check_finite, "Inverse dynamics torques must be finite")
def mujoco_inverse_dynamics(
    twin: MuJoCoDoublePendulum,
    state: DoublePendulumState,
    qacc: np.ndarray,
) -> np.ndarray:
    """Return joint torques from MuJoCo's ``mj_inverse`` (RNEA)."""
    import mujoco

    data = twin.data
    data.qpos[:] = [state.theta1, state.theta2]
    data.qvel[:] = [state.omega1, state.omega2]
    data.qacc[:] = qacc
    mujoco.mj_inverse(twin.model, data)
    result = np.asarray(data.qfrc_inverse, dtype=float).copy()
    assert result.shape == (2,), "MuJoCo must return two torques"
    return result


def compare_state(
    validator: CrossEngineValidator,
    dynamics: DoublePendulumDynamics,
    twin: MuJoCoDoublePendulum,
    values: tuple[float, float, float, float, float, float],
    index: int,
) -> None:
    """Compare both engines for one state and print a unit-bearing report."""
    theta1, theta2, omega1, omega2, acc1, acc2 = values
    state = DoublePendulumState(
        theta1=theta1, theta2=theta2, omega1=omega1, omega2=omega2
    )
    qacc = np.array([acc1, acc2], dtype=float)

    tau_pendulum = pendulum_inverse_dynamics(dynamics, state, qacc)
    tau_mujoco = mujoco_inverse_dynamics(twin, state, qacc)

    print(
        f"state {index}: q=[{theta1:+.3f}, {theta2:+.3f}] rad  "
        f"v=[{omega1:+.3f}, {omega2:+.3f}] rad/s  "
        f"a=[{acc1:+.3f}, {acc2:+.3f}] rad/s^2"
    )
    print(f"  pendulum tau = {np.array2string(tau_pendulum, precision=9)} N·m")
    print(f"  MuJoCo   tau = {np.array2string(tau_mujoco, precision=9)} N·m")

    result = validator.compare_states(
        "pendulum",
        tau_pendulum,
        "MuJoCo",
        tau_mujoco,
        metric="torque",
    )
    status = "ok" if result.passed else "FAIL"
    print(f"  max deviation = {result.max_deviation:.3e} N·m [{status}]")
    if result.max_deviation > TORQUE_TOLERANCE_NM:
        raise AssertionError(
            f"state {index}: tau deviation {result.max_deviation:.3e} N·m"
        )


def main() -> int:
    """Run the cross-engine inverse-dynamics comparison."""
    print("Cross-engine inverse dynamics: pendulum (pure Python) vs MuJoCo")

    dynamics = DoublePendulumDynamics()
    twin = build_mujoco_double_pendulum(dynamics)
    if twin is None:
        print("MuJoCo is unavailable; skip the cross-engine comparison.")
        return 0

    validator = CrossEngineValidator()
    for index, values in enumerate(STATES):
        compare_state(validator, dynamics, twin, values, index)

    print("Cross-engine inverse dynamics: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
