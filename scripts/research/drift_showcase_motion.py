"""Synthetic planar forward motion for the two signed-work phases (#18155).

The top is a rest state. Impact is a declared timing reference beyond this
trace. The model has fixed shoulders, a rigid club and no impact solve.
"""

from __future__ import annotations

import numpy as np

from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm
from scripts.research.proximal_distal_energy.forward_two_arm import (
    ForwardTwoArmConfig,
    ForwardTwoArmTrace,
    constant_control,
    rollout_forward_two_arm,
)

IMPACT_S = 0.120
STEP_S = 1 / 16_000


def example() -> tuple[ForwardTwoArmTrace, arm.TwoArmParams]:
    """Integrate from rest through the sample 20 ms before synthetic impact."""
    params = arm.TwoArmParams.publication_default()
    q = params.consistent_configuration(
        club_center=np.array([0.36, 0.01]),
        club_angle_rad=1.25,
        right_elbow_branch=-1,
        left_elbow_branch=1,
    )
    command = arm.TwoArmControl(
        right_shoulder_nm=-28,
        right_elbow_nm=-5,
        right_wrist_nm=-3,
        left_shoulder_nm=-30,
        left_elbow_nm=-6,
        left_wrist_nm=-4,
    )
    config = ForwardTwoArmConfig(duration_s=IMPACT_S - 0.020, step_s=STEP_S)
    trace = rollout_forward_two_arm(
        q, np.zeros_like(q), constant_control(command), params, config
    )
    return trace, params


def lead_height_m(q: np.ndarray, params: arm.TwoArmParams) -> float:
    """Signed left hand height relative to the left shoulder, positive upward."""
    points = arm.kinematics(q, params)
    return float(points["left_hand"][1] - points["left_shoulder"][1])


def horizontal_index(trace: ForwardTwoArmTrace, params: arm.TwoArmParams) -> int:
    """Pick the first sample at or below shoulder height after starting above.

    Both phases include this achieved sample. Use `lead_height_m` on it to
    report the signed crossing residual without interpolating the motion.

    Raises:
        ValueError: If the samples are invalid or the crossing is not interior.
    """
    if (
        trace.time.ndim != 1
        or trace.q.shape != (len(trace.time), arm.N_COORDINATES)
        or not np.isfinite(trace.time).all()
        or not np.all(np.diff(trace.time) > 0)
        or not np.isfinite(trace.q).all()
    ):
        raise ValueError("expected aligned finite states and increasing sample times")
    for index, q in enumerate(trace.q):
        if lead_height_m(np.asarray(q), params) <= 0:
            if 0 < index < len(trace.time) - 1:
                return index
            break
    raise ValueError("lead arm must cross horizontal from above within the trace")
