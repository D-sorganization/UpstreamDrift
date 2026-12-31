"""Lead-in sensitivity of a stiffness comparison on the reference arc (#17197)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("mujoco")

from src.shared.python.club_fitting import flex_sweep  # noqa: E402
from src.shared.python.club_fitting.grip_driven_shaft import (  # noqa: E402
    HeadGeometry,
    simulate_grip_driven_shaft,
)
from src.shared.python.club_fitting.grip_motion import (  # noqa: E402
    ClubPoseTrack,
    load_settings,
)
from src.shared.python.motion_matching import club_models as cm  # noqa: E402
from src.shared.python.motion_matching.club_shaft_chain import (  # noqa: E402
    build_shaft_chain,
)

pytestmark = pytest.mark.unit

HEAD = HeadGeometry(np.array([0.0, 0.0, cm.HEAD_HEIGHT_M]), np.array([1.0, 0.0, 0.0]))
#: Centre of the band every lead-in time must stay in, m/s. The band is one
#: allowance wide and excludes zero, so it bounds the spread and fixes the sign.
BAND_CENTRE_MPS = -0.035
SOFT_SCALE = 0.8


def reference_arc() -> ClubPoseTrack:
    """The synthetic planar arc of the #17197 table; not a measured swing.

    Arm and club turn as one lever about a hub 0.70 m from the grip, in a plane
    0.90 rad above the ground, reaching 28 rad/s at impact (t = 0) with a
    constant 60 rad/s^2. The head moves along +x at impact.
    """
    t = np.linspace(-0.75, 0.05, 401)
    angle = 28.0 * t + 0.5 * 60.0 * t**2
    forward = np.array([1.0, 0.0, 0.0])
    shaft = np.array([0.0, -math.cos(0.90), -math.sin(0.90)])
    at_impact = np.column_stack([forward, shaft, np.cross(forward, shaft)])
    turn = Rotation.from_rotvec(np.outer(angle, np.cross(shaft, forward)))
    rotation = turn.as_matrix() @ at_impact
    return ClubPoseTrack(t, 0.70 * rotation[:, :, 1], rotation)


def club_speed_change_mps(lead_in_s: float) -> float:
    """Impact club speed at ``SOFT_SCALE`` minus the rated shaft's."""
    # 0.5 ms gives the 0.2 ms changes to four decimals; 1 ms diverges.
    cfg = dataclasses.replace(
        load_settings(),
        lead_in_s=lead_in_s,
        integration_dt_s=5e-4,
        post_impact_s=0.002,
        record_every=1,
        chain_links=4,
    )
    track = reference_arc()
    rated, soft = (
        simulate_grip_driven_shaft(
            track,
            build_shaft_chain(cm.DRIVER, cfg.chain_links, stiffness_scale=scale),
            HEAD,
            0.0,
            cfg,
        ).at_vector_norm("head_velocity_mps", 0.0)
        for scale in (1.0, SOFT_SCALE)
    )
    return soft - rated


#: Lead-in times of the largest and the smallest change. Found on a 12.5 ms grid
#: from 0.20 s to 0.45 s, refined to 2.5 ms around both.
EXTREME_LEAD_INS_S = (0.235, 0.325)


@pytest.mark.parametrize(
    "lead_in_s",
    [0.20]
    + [
        pytest.param(s, marks=pytest.mark.slow)
        for s in (*EXTREME_LEAD_INS_S, 0.25, 0.30, 0.35, 0.40, 0.45)
    ],
)
def test_stiffness_change_stays_in_one_allowance_band(lead_in_s: float) -> None:
    """All lead-in times share one band, so they differ by at most its width."""
    half_width = flex_sweep.LEAD_IN_ALLOWANCE_MPS / 2.0
    assert BAND_CENTRE_MPS + half_width < 0.0
    assert abs(club_speed_change_mps(lead_in_s) - BAND_CENTRE_MPS) <= half_width


def test_the_disclosure_states_the_tested_allowance() -> None:
    allowance = f"{flex_sweep.LEAD_IN_ALLOWANCE_MPS:.3f} m/s"
    assert flex_sweep.LEAD_IN_ALLOWANCE_MPS == 0.040
    assert allowance in flex_sweep.DISCLOSURES["start_state_lead_in_sensitivity"]
