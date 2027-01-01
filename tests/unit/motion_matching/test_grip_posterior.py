"""Unit tests for the shared per-golfer 6-DOF grip posterior (#18296).

Synthetic marked references only — the physical marked two-camera pilot
(#18295) is not yet available.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching import grip_posterior as gp

Array = NDArray[np.float64]


def _make_pose(rot: Array, trans: Array) -> Array:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rot
    pose[:3, 3] = trans
    return pose


def _synthetic_swing(
    swing_id: str,
    route: str,
    true_transform: Array,
    *,
    rng: np.random.Generator,
    n_frames: int = 16,
    address_frame: int = 0,
    noise_rot_rad: float = 0.005,
    noise_trans_m: float = 0.001,
    marked_reference: bool = True,
    forearm_to_hand: Array | None = None,
    wrist_base: Array | None = None,
) -> gp.SwingGripObservation:
    """Build one synthetic swing with a known lead-parented hand-to-club SE(3)."""
    hand_poses = np.zeros((n_frames, 4, 4), dtype=np.float64)
    club_poses = np.zeros((n_frames, 4, 4), dtype=np.float64)
    t = np.linspace(0.0, 1.0, n_frames)
    for k, tk in enumerate(t):
        hand_rot = Rotation.from_euler(
            "XYZ",
            [
                0.35 * np.sin(2.0 * np.pi * tk),
                0.55 * np.cos(1.5 * np.pi * tk),
                0.80 * (tk - 0.5),
            ],
        ).as_matrix()
        hand_pos = np.array(
            [0.12 * np.sin(np.pi * tk), -0.08 * tk, 0.90 + 0.35 * np.sin(np.pi * tk)]
        )
        t_hand = _make_pose(hand_rot, hand_pos)
        hand_poses[k] = t_hand

        t_club = t_hand @ true_transform
        rot_noise = Rotation.from_rotvec(rng.normal(0.0, noise_rot_rad, 3)).as_matrix()
        pos_noise = rng.normal(0.0, noise_trans_m, 3)
        club_poses[k] = _make_pose(
            t_club[:3, :3] @ rot_noise, t_club[:3, 3] + pos_noise
        )

    return gp.SwingGripObservation(
        swing_id=swing_id,
        route=route,
        hand_poses_world=hand_poses,
        club_poses_world=club_poses,
        address_frame=address_frame,
        sigma_rot_rad=max(noise_rot_rad, 0.002),
        sigma_trans_m=max(noise_trans_m, 0.001),
        forearm_to_hand=forearm_to_hand,
        wrist_base=wrist_base,
        marked_reference=marked_reference,
        provenance="synthetic_marked_reference",
    )


@pytest.mark.unit
def test_transform_round_trip() -> None:
    params = np.array([0.12, -0.25, 0.30, 0.015, -0.032, 0.008], dtype=np.float64)
    t_mat = gp.transform_matrix_from_params(params)
    assert t_mat.shape == (4, 4)
    np.testing.assert_allclose(t_mat[:3, :3] @ t_mat[:3, :3].T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(t_mat[:3, :3]), 1.0, atol=1e-12)
    recovered = gp.params_from_transform_matrix(t_mat)
    np.testing.assert_allclose(recovered, params, atol=1e-12)

    with pytest.raises(ValueError, match="shape"):
        gp.transform_matrix_from_params(np.zeros(5))
    with pytest.raises(ValueError, match="finite"):
        gp.transform_matrix_from_params(np.array([np.nan, 0, 0, 0, 0, 0]))


@pytest.mark.unit
def test_prior_rejects_invalid_and_forced_face_squaring() -> None:
    prior = gp.GripPosteriorPrior()
    assert not hasattr(prior, "bow_injection_rad")
    assert np.all(prior.std_translation_m <= 0.010)
    assert prior.face_prior_mean_rad is None
    assert prior.face_prior_std_rad is None

    with pytest.raises(ValueError, match="std_translation_m"):
        gp.GripPosteriorPrior(std_translation_m=np.array([0.0, 0.005, 0.005]))
    with pytest.raises(ValueError, match="std_rotvec_rad"):
        gp.GripPosteriorPrior(std_rotvec_rad=np.array([np.inf, 0.2, 0.2]))
    with pytest.raises(ValueError, match="weak"):
        gp.GripPosteriorPrior(
            face_prior_mean_rad=0.0,
            face_prior_std_rad=math.radians(1.0),
        )
    with pytest.raises(ValueError, match="both"):
        gp.GripPosteriorPrior(face_prior_mean_rad=0.0, face_prior_std_rad=None)


@pytest.mark.unit
def test_fit_recovers_synthetic_marked_6dof_within_intervals() -> None:
    rng = np.random.default_rng(42)
    true_params = np.array([0.14, -0.18, 0.22, 0.004, -0.003, 0.002], dtype=np.float64)
    true_t = gp.transform_matrix_from_params(true_params)
    swings = [
        _synthetic_swing("s1", "markerless", true_t, rng=rng),
        _synthetic_swing("s2", "ik_matching", true_t, rng=rng),
        _synthetic_swing("s3", "forward_dynamics", true_t, rng=rng),
    ]
    prior = gp.GripPosteriorPrior()
    posterior = gp.fit_grip_posterior(swings, prior=prior)

    assert posterior.validation_source == "synthetic_marked_reference"
    assert posterior.overall_passed
    assert all(check.passed for check in posterior.address_checks)

    rot_err_deg = math.degrees(
        float(np.linalg.norm(posterior.params[:3] - true_params[:3]))
    )
    trans_err_mm = 1000.0 * float(
        np.linalg.norm(posterior.params[3:] - true_params[3:])
    )
    assert rot_err_deg < 2.0
    assert trans_err_mm < 2.0

    for i, name in enumerate(gp.DOF_NAMES):
        lo, hi = posterior.credible_interval_95[name]
        assert lo <= true_params[i] <= hi, (
            f"{name}: {true_params[i]} not in [{lo}, {hi}]"
        )
        assert posterior.channel_labels[name] == "measured"


@pytest.mark.unit
def test_unmarked_observations_flag_channels_prior_dominated() -> None:
    rng = np.random.default_rng(18297)
    true_t = gp.transform_matrix_from_params(
        np.array([0.05, -0.04, 0.03, 0.0, 0.0, 0.0])
    )
    swings = [
        _synthetic_swing(
            "markerless_unmarked",
            "markerless",
            true_t,
            rng=rng,
            marked_reference=False,
        )
    ]
    posterior = gp.fit_grip_posterior(swings)
    assert all(
        posterior.channel_labels[name] == "prior-dominated" for name in gp.DOF_NAMES
    )


@pytest.mark.unit
def test_shared_posterior_serves_all_three_matching_routes() -> None:
    rng = np.random.default_rng(18298)
    true_t = gp.transform_matrix_from_params(
        np.array([0.08, -0.06, 0.10, 0.002, -0.001, 0.001])
    )
    posterior = gp.fit_grip_posterior(
        [_synthetic_swing("s1", "ik_matching", true_t, rng=rng)]
    )
    for route in gp.MATCHING_ROUTES:
        view = gp.posterior_for_route(posterior, route)
        assert view.route == route
        np.testing.assert_allclose(
            view.hand_to_club, posterior.hand_to_club, atol=1e-12
        )
        np.testing.assert_allclose(view.covariance, posterior.covariance, atol=1e-12)
    with pytest.raises(ValueError, match="route"):
        gp.posterior_for_route(posterior, "unknown_route")


@pytest.mark.parametrize("fault", ["wrong_frame", "sign_flip", "wrong_grip"])
@pytest.mark.unit
def test_address_check_flags_frame_sign_and_grip_errors(fault: str) -> None:
    rng = np.random.default_rng(18299)
    true_params = np.array([0.10, -0.12, 0.15, 0.003, -0.002, 0.001], dtype=np.float64)
    true_t = gp.transform_matrix_from_params(true_params)
    clean = _synthetic_swing("clean", "ik_matching", true_t, rng=rng)
    posterior = gp.fit_grip_posterior([clean])

    bad = _synthetic_swing(
        "bad", "ik_matching", true_t, rng=rng, noise_rot_rad=0.0, noise_trans_m=0.0
    )
    bad_club = bad.club_poses_world.copy()
    if fault == "wrong_frame":
        # Swap X and Y columns and negate Z to keep det=+1 (90 deg axis swap error).
        perm = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        bad_club[:, :3, :3] = bad_club[:, :3, :3] @ perm
    elif fault == "sign_flip":
        flipped_t = gp.transform_matrix_from_params(-true_params)
        bad_club = bad.hand_poses_world @ flipped_t
    else:
        shifted_t = gp.transform_matrix_from_params(
            true_params + np.array([0.0, 0.0, 0.0, 0.040, 0.0, 0.0])
        )
        bad_club = bad.hand_poses_world @ shifted_t

    bad_obs = gp.SwingGripObservation(
        swing_id="bad",
        route=bad.route,
        hand_poses_world=bad.hand_poses_world,
        club_poses_world=bad_club,
        address_frame=0,
        sigma_rot_rad=bad.sigma_rot_rad,
        sigma_trans_m=bad.sigma_trans_m,
        provenance=bad.provenance,
    )
    check = gp.check_swing_address(posterior, bad_obs)
    assert not check.passed
    assert (check.rot_residual_deg > 10.0) or (check.trans_residual_mm > 15.0)


@pytest.mark.unit
def test_weak_face_prior_does_not_force_square_face() -> None:
    rng = np.random.default_rng(18300)
    open_face_rad = math.radians(18.0)
    true_params = np.array([0.0, open_face_rad, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    true_t = gp.transform_matrix_from_params(true_params)
    swings = [
        _synthetic_swing("open", "ik_matching", true_t, rng=rng, noise_rot_rad=0.003)
    ]
    prior = gp.GripPosteriorPrior(
        face_prior_mean_rad=0.0,
        face_prior_std_rad=math.radians(30.0),
    )
    posterior = gp.fit_grip_posterior(swings, prior=prior)
    assert abs(math.degrees(posterior.params[1] - open_face_rad)) < 3.0


@pytest.mark.unit
def test_held_out_swings_do_not_degrade() -> None:
    rng = np.random.default_rng(18301)
    true_params = np.array([0.16, -0.20, 0.14, 0.004, -0.004, 0.002], dtype=np.float64)
    true_t = gp.transform_matrix_from_params(true_params)
    cal = [
        _synthetic_swing(f"cal_{i}", "ik_matching", true_t, rng=rng) for i in range(3)
    ]
    held_out = [
        _synthetic_swing(f"ho_{i}", "forward_dynamics", true_t, rng=rng)
        for i in range(2)
    ]
    posterior = gp.fit_grip_posterior(cal)
    report = gp.evaluate_held_out_swings(posterior, held_out)

    assert report.all_passed
    assert report.rms_rot_deg <= report.baseline_rms_rot_deg
    assert report.rms_trans_mm <= report.baseline_rms_trans_mm
    assert report.rms_rot_deg < 2.0
    assert report.rms_trans_mm < 2.0


@pytest.mark.unit
def test_forearm_roll_labelled_per_18304_with_mirrored_wrist_base() -> None:
    rng = np.random.default_rng(18302)
    true_t = gp.transform_matrix_from_params(np.zeros(6))
    # Mirrored right wrist base: base.T @ [0, 0, 1] == [0, +1, 0] (#18293).
    mirrored_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    f2h = np.repeat(mirrored_base[None, :, :], 16, axis=0)
    swing = _synthetic_swing(
        "mirrored_r",
        "ik_matching",
        true_t,
        rng=rng,
        forearm_to_hand=f2h,
        wrist_base=mirrored_base,
    )
    posterior = gp.fit_grip_posterior([swing])
    assert "forearm_roll" in posterior.wrist_channel_summary
    assert (
        posterior.wrist_channel_summary["forearm_roll"]["axis_label"] == "forearm_roll"
    )


@pytest.mark.unit
def test_preconditions_reject_bad_observations() -> None:
    rng = np.random.default_rng(18303)
    true_t = np.eye(4)
    swing = _synthetic_swing("ok", "ik_matching", true_t, rng=rng)

    with pytest.raises(ValueError, match="non-empty"):
        gp.fit_grip_posterior([])
    with pytest.raises(ValueError, match="address_frame"):
        gp.SwingGripObservation(
            swing_id="bad_addr",
            route="ik_matching",
            hand_poses_world=swing.hand_poses_world,
            club_poses_world=swing.club_poses_world,
            address_frame=99,
            sigma_rot_rad=0.01,
            sigma_trans_m=0.001,
        )
    with pytest.raises(ValueError, match="route"):
        gp.SwingGripObservation(
            swing_id="bad_route",
            route="not_a_route",
            hand_poses_world=swing.hand_poses_world,
            club_poses_world=swing.club_poses_world,
            address_frame=0,
            sigma_rot_rad=0.01,
            sigma_trans_m=0.001,
        )
    with pytest.raises(ValueError, match="sigma_rot_rad"):
        gp.SwingGripObservation(
            swing_id="bad_sigma",
            route="ik_matching",
            hand_poses_world=swing.hand_poses_world,
            club_poses_world=swing.club_poses_world,
            address_frame=0,
            sigma_rot_rad=0.0,
            sigma_trans_m=0.001,
        )


@pytest.mark.unit
@pytest.mark.parametrize(("axis", "offset"), [(0, 0.05), (3, 0.004)])
def test_held_out_rejects_single_metric_regression(axis: int, offset: float) -> None:
    rng = np.random.default_rng(18353)
    params = np.zeros(6)
    params[axis] = offset
    train, held = [
        _synthetic_swing(
            name, "ik_matching", transform, rng=rng, noise_rot_rad=0, noise_trans_m=0
        )
        for name, transform in (
            ("train", gp.transform_matrix_from_params(params)),
            ("held", np.eye(4)),
        )
    ]
    report = gp.evaluate_held_out_swings(gp.fit_grip_posterior([train]), [held])
    assert report.checks[0].passed
    assert not report.all_passed


@pytest.mark.unit
@pytest.mark.parametrize(("axis", "offset"), [(1, 1.57), (3, 0.04)])
def test_calibration_cannot_absorb_systematic_fault(axis: int, offset: float) -> None:
    params = np.zeros(6)
    params[axis] = offset
    swing = _synthetic_swing(
        "fault",
        "ik_matching",
        gp.transform_matrix_from_params(params),
        rng=np.random.default_rng(18353),
    )
    posterior = gp.fit_grip_posterior([swing])
    assert not posterior.overall_passed
    assert not posterior.address_checks[0].passed


@pytest.mark.unit
def test_only_marked_contributors_qualify_measurements() -> None:
    from dataclasses import replace

    rng = np.random.default_rng(18353)
    marked = _synthetic_swing("marked", "ik_matching", np.eye(4), rng=rng)
    base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    pseudo = _synthetic_swing(
        "pseudo",
        "markerless",
        np.eye(4),
        rng=rng,
        marked_reference=False,
        wrist_base=base,
        forearm_to_hand=np.repeat(base[None], 16, axis=0),
    )
    weak = replace(marked, sigma_trans_m=1.0, sigma_rot_rad=10.0)
    posterior = gp.fit_grip_posterior([weak, pseudo])
    assert set(posterior.channel_labels.values()) == {"prior-dominated"}
    assert (
        posterior.wrist_channel_summary["forearm_roll"]["observability"]
        == "prior-dominated"
    )
    mixed = gp.fit_grip_posterior([replace(marked, sigma_trans_m=1.0), pseudo])
    assert mixed.channel_labels["rx"] == "measured"
    assert mixed.channel_labels["tx"] == "prior-dominated"


@pytest.mark.unit
@pytest.mark.parametrize(
    "true_params",
    [
        np.zeros(6, dtype=np.float64),
        np.array([0.4, -0.3, 0.2, 0.01, -0.008, 0.005], dtype=np.float64),
    ],
)
def test_held_out_valid_control_passes_when_truth_equals_prior_mean(
    true_params: Array,
) -> None:
    """Valid control (review finding #1): truth == prior mean must usually pass."""
    true_t = gp.transform_matrix_from_params(true_params)
    prior = gp.GripPosteriorPrior(
        mean_rotvec_rad=true_params[:3],
        mean_translation_m=true_params[3:],
    )
    failures = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        cal = [
            _synthetic_swing(f"c{i}", "ik_matching", true_t, rng=rng) for i in range(3)
        ]
        ho = [
            _synthetic_swing(f"h{i}", "ik_matching", true_t, rng=rng) for i in range(2)
        ]
        posterior = gp.fit_grip_posterior(cal, prior=prior)
        report = gp.evaluate_held_out_swings(posterior, ho)
        assert report.rot_margin_deg > 0.0
        assert report.trans_margin_mm > 0.0
        if not report.all_passed:
            failures += 1
    assert failures == 0, f"expected 0/200 valid-control failures, got {failures}/200"


@pytest.mark.unit
def test_held_out_noise_margin_scales_with_observation_noise() -> None:
    """Held-out degradation margin must scale monotonically with observation noise."""
    rng = np.random.default_rng(18354)
    low_noise = [
        _synthetic_swing(
            "low",
            "ik_matching",
            np.eye(4),
            rng=rng,
            noise_rot_rad=0.002,
            noise_trans_m=0.001,
        )
    ]
    high_noise = [
        _synthetic_swing(
            "high",
            "ik_matching",
            np.eye(4),
            rng=rng,
            noise_rot_rad=0.010,
            noise_trans_m=0.005,
        )
    ]
    posterior = gp.fit_grip_posterior(low_noise)
    rep_low = gp.evaluate_held_out_swings(posterior, low_noise)
    rep_high = gp.evaluate_held_out_swings(posterior, high_noise)
    assert rep_high.rot_margin_deg == pytest.approx(5.0 * rep_low.rot_margin_deg)
    assert rep_high.trans_margin_mm == pytest.approx(5.0 * rep_low.trans_margin_mm)


@pytest.mark.unit
def test_gross_frame_limit_is_independent_of_prior_width() -> None:
    """Review finding #2: widening std_rotvec_rad must not hide gross frame errors."""
    rng = np.random.default_rng(18355)
    # 45 deg about X fails even under the default prior.
    t_45 = gp.transform_matrix_from_params(
        np.array([math.radians(45.0), 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    swing_45 = _synthetic_swing("err45", "ik_matching", t_45, rng=rng)
    post_45 = gp.fit_grip_posterior([swing_45])
    assert not post_45.overall_passed
    assert not post_45.address_checks[0].passed
    assert post_45.address_checks[0].nominal_rot_limit_deg == pytest.approx(
        gp.DEFAULT_GROSS_FRAME_ROT_LIMIT_DEG
    )

    # 162 deg about X fails even with a very wide prior (std = 1.05 rad).
    wide_prior = gp.GripPosteriorPrior(std_rotvec_rad=np.full(3, 1.05))
    t_162 = gp.transform_matrix_from_params(
        np.array([math.radians(162.0), 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    swing_162 = _synthetic_swing("err162", "ik_matching", t_162, rng=rng)
    post_162 = gp.fit_grip_posterior([swing_162], prior=wide_prior)
    assert not post_162.overall_passed
    assert not post_162.address_checks[0].passed
    assert post_162.address_checks[0].nominal_rot_limit_deg == pytest.approx(
        gp.DEFAULT_GROSS_FRAME_ROT_LIMIT_DEG
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("injected", "expected_pass", "expected_status"),
    [
        (np.zeros(6), True, "reference_verified"),
        (
            np.array([0.0, math.radians(-25.0), 0.0, 0.0, 0.0, 0.0]),
            False,
            "reference_failed",
        ),
        (
            np.array([math.radians(45.0), 0.0, 0.0, 0.0, 0.0, 0.0]),
            False,
            "reference_failed",
        ),
        (np.array([0.0, 0.0, 0.0, -0.007, 0.0, 0.0]), False, "reference_failed"),
        (
            np.array([math.radians(90.0), 0.0, 0.0, 0.0, 0.0, 0.0]),
            False,
            "reference_failed",
        ),
    ],
)
def test_reference_transform_rejects_sign_flip_and_frame_errors(
    injected: Array,
    expected_pass: bool,
    expected_status: str,
) -> None:
    """Review finding #2: an independent reference rejects sign flips and frame errors."""
    rng = np.random.default_rng(18356)
    swing = _synthetic_swing(
        "ref_check",
        "ik_matching",
        gp.transform_matrix_from_params(injected),
        rng=rng,
    )
    posterior = gp.fit_grip_posterior([swing], reference_transform=np.eye(4))
    assert posterior.overall_passed is expected_pass
    assert posterior.verification_status == expected_status
    assert posterior.reference_verified is expected_pass


@pytest.mark.unit
def test_unverified_status_without_reference_transform() -> None:
    """Without an independent reference, the fit must report itself unverified."""
    rng = np.random.default_rng(18357)
    swing = _synthetic_swing("no_ref", "ik_matching", np.eye(4), rng=rng)
    posterior = gp.fit_grip_posterior([swing])
    assert posterior.verification_status == "unverified_no_reference"
    assert posterior.reference_verified is False


@pytest.mark.unit
@pytest.mark.parametrize("roll_deg", [0.0, 20.0, -35.0])
def test_shaft_twist_decomposition_matches_roll_under_pitch(roll_deg: float) -> None:
    """Review finding #3: twist about club Y equals roll even at 90 deg pitch."""
    rot = Rotation.from_euler("X", 90.0, degrees=True) * Rotation.from_euler(
        "Y", roll_deg, degrees=True
    )
    rotvec = rot.as_rotvec()
    twist_rad = gp.shaft_twist_angle_rad(rotvec)
    assert math.degrees(twist_rad) == pytest.approx(roll_deg, abs=1e-10)


@pytest.mark.unit
def test_face_prior_constrains_shaft_twist_not_rotvec_y() -> None:
    """Review finding #3/#4: weak face prior pulls shaft twist under 90 deg pitch."""
    from dataclasses import replace

    rng = np.random.default_rng(18358)
    pitch_rot = Rotation.from_euler("X", 90.0, degrees=True)
    true_rot = pitch_rot * Rotation.from_euler("Y", 20.0, degrees=True)
    true_t = gp.transform_matrix_from_params(
        np.concatenate([true_rot.as_rotvec(), np.zeros(3)])
    )
    swing = replace(
        _synthetic_swing(
            "pitched",
            "ik_matching",
            true_t,
            rng=rng,
            noise_rot_rad=0.0,
            noise_trans_m=0.0,
        ),
        sigma_rot_rad=0.5,
    )
    base_prior = gp.GripPosteriorPrior(
        mean_rotvec_rad=pitch_rot.as_rotvec(),
        std_rotvec_rad=np.full(3, math.radians(40.0)),
    )
    with_face = gp.GripPosteriorPrior(
        mean_rotvec_rad=pitch_rot.as_rotvec(),
        std_rotvec_rad=np.full(3, math.radians(40.0)),
        face_prior_mean_rad=0.0,
        face_prior_std_rad=math.radians(5.0),
    )
    post_no_face = gp.fit_grip_posterior([swing], prior=base_prior)
    post_face = gp.fit_grip_posterior([swing], prior=with_face)
    twist_no_face = abs(gp.shaft_twist_angle_rad(post_no_face.params[:3]))
    twist_face = abs(gp.shaft_twist_angle_rad(post_face.params[:3]))
    assert twist_face < twist_no_face - math.radians(2.0)


@pytest.mark.unit
def test_tight_translation_prior_shrinks_noisy_fit() -> None:
    """Review finding #4: removing the Gaussian prior term must fail this test."""
    from dataclasses import replace

    rng = np.random.default_rng(18359)
    true_t = gp.transform_matrix_from_params(
        np.array([0.0, 0.0, 0.0, 0.012, 0.0, 0.0], dtype=np.float64)
    )
    swing = replace(
        _synthetic_swing(
            "noisy_t",
            "ik_matching",
            true_t,
            rng=rng,
            noise_rot_rad=0.0,
            noise_trans_m=0.0,
        ),
        sigma_trans_m=0.050,
    )
    tight_prior = gp.GripPosteriorPrior(std_translation_m=np.full(3, 0.005))
    wide_prior = gp.GripPosteriorPrior(std_translation_m=np.full(3, 0.500))
    post_tight = gp.fit_grip_posterior([swing], prior=tight_prior)
    post_wide = gp.fit_grip_posterior([swing], prior=wide_prior)
    assert abs(post_tight.params[3]) < 0.5 * abs(post_wide.params[3])
