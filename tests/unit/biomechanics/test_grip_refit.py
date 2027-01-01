"""Synthetic bilateral calibration and single-sample WP3 boundary checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.grip_refit import (
    GripObservation,
    audit_refit,
    fit_grip_frames,
    refit_study,
)

pytestmark = pytest.mark.unit


def poses(n):
    return np.tile(np.eye(4), (n, 2, 1, 1))


def readings(n=7):
    return GripObservation(np.zeros((n, 2, 3)), poses(n), np.zeros((n, 3)), np.zeros(n))


def audit(obs, impact=3):
    return audit_refit(obs, fit_grip_frames(poses(1)), impact=impact)


def test_inclusive_bilateral_and_impact_only_thresholds():
    obs = readings()
    obs.clubhead_error_m[0, 0] = 0.018
    obs.clubhead_error_m[3] = [0.003, 0.004, 0]
    obs.clubhead_error_rad[3] = -np.deg2rad(1)
    obs.hand_in_club[-1, 0, 1, 3] = 0.003
    obs.hand_in_club[1, 1, :3, :3] = Rotation.from_rotvec(
        [0, 0, np.deg2rad(3)]
    ).as_matrix()
    result = audit(obs)
    assert result.passed
    assert result.impact_m == 0.005 and result.wrist.max_clubhead_mm == 18
    assert result.wrist.max_bushing_deg == pytest.approx(3)


@pytest.mark.parametrize("what", ["position", "angle", "left", "right", "coupled"])
def test_one_sample_excess_fails(what):
    obs = readings()
    if what == "position":
        obs.clubhead_error_m[3, 2] = np.nextafter(0.005, 1)
    if what == "angle":
        obs.clubhead_error_rad[3] = -np.nextafter(np.deg2rad(1), 1)
    if what == "left":
        obs.hand_in_club[2, 0, 0, 3] = np.nextafter(0.003, 1)
    if what == "right":
        obs.hand_in_club[6, 1, :3, :3] = Rotation.from_euler(
            "X", 3.001, degrees=True
        ).as_matrix()
    if what == "coupled":
        obs.wrists_rad[4, 1] = np.deg2rad([70, 18, 0])
    assert not audit(obs).passed


def test_contracts_reject_invalid_frames_and_missing_evidence():
    for i in (-1, True, 7, 2.5):
        with pytest.raises(ValueError):
            audit(readings(), i)
    for data in (np.ones((7, 2)), np.full((7, 2, 3), np.nan), np.ones((7, 2, 3), bool)):
        with pytest.raises(ValueError):
            audit(replace(readings(), wrists_rad=data))
    bad = poses(2)
    bad[0, 1, 1, 1] = -1
    with pytest.raises(ValueError):
        fit_grip_frames(bad)
    bad = poses(2)
    bad[1, 0, :2, :2] *= -1
    with pytest.raises(ValueError):
        fit_grip_frames(bad)


def test_same_fitted_frames_and_seed_across_controlled_ablations():
    calibration = poses(2)
    calibration[:, 1, 0, 3] = [0.019, 0.021]
    seed = np.zeros((9, 2))
    seed[4] = [0.1, -0.1]

    def fk(q):
        obs = readings(len(q))
        obs.hand_in_club[:, 1, 0, 3] = 0.021 + 0.02 * q[:, 0]
        obs.wrists_rad[:, 1, 1:] = q + [0.03, 0.12]
        return obs

    study = refit_study(seed, calibration, fk, impact=4, trail="R")
    assert study.frames[1, 0, 3] == pytest.approx(0.020)
    assert study.full.audit.passed and study.full.audit.wrist.frames == 9
    assert study.full.q_rad[0, 0] < study.no_trail.q_rad[0, 0]
    assert abs(study.full.q_rad[0, 1]) < abs(study.equal_weights.q_rad[0, 1])

    def rough(q):
        return np.linalg.norm(np.diff(q, n=2, axis=0))

    assert rough(study.full.q_rad) < rough(study.no_smoothing.q_rad)
    assert not study.frames.flags.writeable and not study.full.q_rad.flags.writeable
    np.testing.assert_array_equal(seed[4], [0.1, -0.1])


def test_rotation_just_above_limit_and_calibration_invariance():
    obs = readings()
    obs.hand_in_club[0, 1, :3, :3] = Rotation.from_rotvec(
        [0, 0, np.nextafter(np.deg2rad(3), 1)]
    ).as_matrix()
    assert not audit(obs).passed
    clock = Rotation.from_euler("Y", [179, -179], degrees=True)
    address = poses(2)
    address[:, 0, :3, :3] = clock.as_matrix()
    assert fit_grip_frames(address)[0, 0, 0] == pytest.approx(-1)


def test_654_frames_and_trail_ablation_does_not_disable_gate():
    n = 654

    def forward(q):
        obs = readings(n)
        obs.hand_in_club[-1, 0, 2, 3] = 0.004
        return obs

    study = refit_study(np.zeros((n, 1)), poses(1), forward, impact=600, trail="L")
    assert not study.no_trail.audit.passed and not study.full.audit.passed
    assert study.full.audit.wrist.frames == n
    assert study.no_trail.audit.wrist.max_bushing_mm == 4


def test_invalid_study_inputs_fail_before_optimizing():
    for shape, side in [((2, 3), "R"), ((4, 3), "unknown")]:
        with pytest.raises(ValueError):
            refit_study(
                np.zeros(shape),
                poses(1),
                lambda q: pytest.fail("unexpected FK"),
                impact=1,
                trail=side,
            )
    with pytest.raises(ValueError, match="unaligned"):
        refit_study(
            np.zeros((3, 1)), poses(1), lambda q: readings(4), impact=1, trail="R"
        )


@pytest.mark.parametrize("weight", [0, -1, True, np.nan, np.inf])
def test_only_the_controlled_runs_can_remove_a_term(weight):
    with pytest.raises(ValueError):
        refit_study(
            np.zeros((4, 2)),
            poses(1),
            lambda q: readings(4),
            impact=1,
            trail="L",
            trail_stiffness=weight,
        )
