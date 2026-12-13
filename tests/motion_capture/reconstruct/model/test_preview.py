"""Permissive keypoint-to-IK preview seed (#16390 WP-1)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.motion_capture.reconstruct.__main__ import lab_rig
from src.motion_capture.reconstruct.model import ArticulatedModel, FitOptions
from src.motion_capture.reconstruct.model.golfer import (
    GOLFER_LANDMARK_MAP,
    golfer_model,
)
from src.motion_capture.reconstruct.model.preview import (
    PROVENANCE_TAG,
    PreviewSeed,
    fit_preview_ik,
    preview_seed,
)
from src.motion_capture.reconstruct.model.registry import get_model
from src.motion_capture.reconstruct.skeleton import JOINT_NAMES
from src.shared.python.pose_estimation.mediapipe_estimator import MediaPipeEstimator

pytestmark = pytest.mark.unit
FPS = 30.0


def _mediapipe_names() -> list[str]:
    return [
        MediaPipeEstimator.LANDMARK_MAP[i]
        for i in sorted(MediaPipeEstimator.LANDMARK_MAP)
    ]


def _payload(frames: int = 3, names: list[str] | None = None) -> dict:
    names = names or _mediapipe_names()
    rng = np.random.default_rng(0)
    rows = [
        {
            "camera_id": "preview",
            "time_s": t / FPS,
            "keypoints_px": rng.uniform(0, 1000, (len(names), 2)).tolist(),
            "confidence": np.full(len(names), 0.9).tolist(),
        }
        for t in range(frames)
    ]
    return {
        "fps": FPS,
        "detector_layout": {"name": "mediapipe_pose_33", "keypoint_names": names},
        "frames": rows,
    }


def test_missing_source_joint_leaves_its_landmark_unobserved() -> None:
    payload = _payload(2)
    names = payload["detector_layout"]["keypoint_names"]
    # The strict reconstruct mapper refuses this layout; the preview goes on.
    payload["detector_layout"]["keypoint_names"] = [
        n if n != "left_knee" else "knee_left" for n in names
    ]
    model = golfer_model()
    seed = preview_seed(payload, GOLFER_LANDMARK_MAP, model)
    k = model.landmark_names.index("left_knee")
    assert (seed.confidence[:, k] == 0).all()
    assert np.isnan(seed.keypoints_px[:, k]).all()
    assert seed.coverage()["left_knee"] == 0.0
    assert (seed.confidence[:, model.landmark_names.index("nose")] > 0).all()


def test_low_confidence_and_gaps_are_masked_not_interpolated() -> None:
    payload = _payload(3)
    wrist = payload["detector_layout"]["keypoint_names"].index("right_wrist")
    payload["frames"][0]["confidence"][wrist] = 0.05  # below the floor
    model = golfer_model()
    seed = preview_seed(payload, GOLFER_LANDMARK_MAP, model)
    k = model.landmark_names.index("right_wrist")
    assert seed.confidence[0, k] == 0.0
    assert np.isnan(seed.keypoints_px[0, k]).all()
    assert (seed.confidence[1:, k] > 0).all()  # neighbours never bridge the gap


def test_unobserved_parent_leaves_a_derived_joint_unobserved() -> None:
    payload = _payload(1)
    hip = payload["detector_layout"]["keypoint_names"].index("left_hip")
    payload["frames"][0]["confidence"][hip] = 0.0
    model = golfer_model()
    seed = preview_seed(payload, GOLFER_LANDMARK_MAP, model)
    pelvis = model.landmark_names.index("pelvis")
    assert seed.confidence[0, pelvis] == 0.0
    assert np.isnan(seed.keypoints_px[0, pelvis]).all()


def test_tuple_source_needs_every_source_observed() -> None:
    payload = _payload(
        1, names=["left_shoulder", "right_shoulder", "left_wrist", "right_wrist"]
    )
    row = payload["frames"][0]
    row["keypoints_px"] = [[0.0, 0.0], [100.0, 0.0], [10.0, 20.0], [30.0, 40.0]]
    row["confidence"] = [0.8, 0.8, 0.6, 0.4]
    registered = get_model("double_pendulum")
    model = ArticulatedModel(registered.spec)
    seed = preview_seed(payload, registered.landmark_map, model)
    hands = model.landmark_names.index("hands")
    np.testing.assert_allclose(seed.keypoints_px[0, hands], [20.0, 30.0])
    assert seed.confidence[0, hands] == pytest.approx(0.4)
    row["confidence"][3] = 0.0  # one wrist lost: no one-sided mean
    seed = preview_seed(payload, registered.landmark_map, model)
    assert seed.confidence[0, hands] == 0.0
    assert np.isnan(seed.keypoints_px[0, hands]).all()


def test_seed_is_badged_model_scenario_and_feeds_the_ik_shape() -> None:
    model = golfer_model()
    seed = preview_seed(_payload(2), GOLFER_LANDMARK_MAP, model)
    assert seed.provenance_tag == PROVENANCE_TAG == "model_scenario"
    assert seed.authoritative is False
    assert seed.source_layout == "mediapipe_pose_33"
    assert seed.frames == 2
    kp, conf = seed.fit_inputs()
    assert kp.shape == (2, 1, len(model.landmark_names), 2)
    assert conf.shape == (2, 1, len(model.landmark_names))
    assert np.isfinite(kp[conf > 0]).all()
    assert np.isnan(kp[conf == 0]).all()


def test_contracts_reject_malformed_payloads() -> None:
    model, payload = golfer_model(), _payload(1)
    for key, value, match in [
        ("frames", [], "frames"),
        ("fps", 0.0, "fps"),
    ]:
        bad = {**payload, key: value}
        with pytest.raises(Exception, match=match):
            preview_seed(bad, GOLFER_LANDMARK_MAP, model)
    bad = _payload(1)
    bad["frames"][0]["confidence"] = [0.9]
    with pytest.raises(Exception, match="confidence"):
        preview_seed(bad, GOLFER_LANDMARK_MAP, model)
    with pytest.raises(Exception, match="min_confidence"):
        preview_seed(payload, GOLFER_LANDMARK_MAP, model, min_confidence=1.5)


def test_fit_preview_ik_matches_a_synthetic_view() -> None:
    model, camera, frames = golfer_model(), lab_rig()[0], 6
    q = np.zeros((frames, model.n_dof))
    q[:, 1] = 1.0
    landmarks = model.landmarks(q)
    px, in_front = camera.project(landmarks.reshape(-1, 3))
    px = px.reshape(frames, len(model.landmark_names), 2)
    kp = np.zeros((frames, len(JOINT_NAMES), 2))
    conf = np.zeros((frames, len(JOINT_NAMES)))
    for name, source in GOLFER_LANDMARK_MAP.to_reconstruct.items():
        li, ji = model.landmark_names.index(name), JOINT_NAMES.index(source)
        kp[:, ji] = px[:, li]
        conf[:, ji] = in_front.reshape(frames, -1)[:, li]
    payload = _payload(frames, names=list(JOINT_NAMES))
    payload["detector_layout"]["name"] = "reconstruct_15"
    for t, row in enumerate(payload["frames"]):
        row["keypoints_px"], row["confidence"] = kp[t].tolist(), conf[t].tolist()
    seed = preview_seed(payload, GOLFER_LANDMARK_MAP, model)
    result = fit_preview_ik(seed, model, camera, options=FitOptions(max_iterations=80))
    assert result.fit.rms_px is not None and result.fit.rms_px < 2.0
    assert result.provenance_tag == "model_scenario" and not result.authoritative
    with pytest.raises(Exception, match="model_scenario"):
        replace(result, provenance_tag="observed")
    with pytest.raises(Exception, match="authoritative"):
        replace(result, authoritative=True)


def _motion_seed(frames: int = 120, fps: float = 30.0, spike: int = 60) -> PreviewSeed:
    names = ("nose", "left_knee")
    kp = np.zeros((frames, len(names), 2))
    kp[:, :, 0] = np.arange(frames)[:, None]
    kp[spike:, 0, 0] += 25.0  # one big frame-to-frame jump at ``spike``
    conf = np.ones((frames, len(names)))
    return PreviewSeed(fps, frames, names, kp, conf, "synthetic_2", 0.3)


def test_trim_centres_a_1_5_s_window_on_peak_motion() -> None:
    seed = _motion_seed()
    trimmed = seed.trim_swing_window(1.5)
    start = 60 - (45 - 1) // 2
    assert trimmed.frames == 45
    np.testing.assert_array_equal(
        trimmed.keypoints_px, seed.keypoints_px[start : start + 45]
    )


def test_trim_keeps_the_preview_badge_and_metadata() -> None:
    seed = _motion_seed()
    trimmed = seed.trim_swing_window(2.0)
    assert trimmed.frames == 60
    assert trimmed.provenance_tag == PROVENANCE_TAG == "model_scenario"
    assert trimmed.authoritative is False
    assert trimmed.landmark_names == seed.landmark_names
    assert trimmed.source_layout == seed.source_layout
    assert trimmed.min_confidence == seed.min_confidence
    assert trimmed.fps == seed.fps


def test_trim_keeps_gaps_and_never_interpolates() -> None:
    seed = _motion_seed()
    kp, conf = seed.keypoints_px.copy(), seed.confidence.copy()
    kp[50, 1], conf[50, 1] = np.nan, 0.0
    seed = replace(seed, keypoints_px=kp, confidence=conf)
    trimmed = seed.trim_swing_window(1.5)
    local = 50 - (60 - (45 - 1) // 2)
    assert np.isnan(trimmed.keypoints_px[local, 1]).all()
    assert trimmed.confidence[local, 1] == 0.0
    np.testing.assert_array_equal(trimmed.keypoints_px, seed.keypoints_px[38:83])


def test_trim_clamps_to_the_start_when_the_peak_is_near_the_edge() -> None:
    seed = _motion_seed(spike=1)
    trimmed = seed.trim_swing_window(1.5)
    np.testing.assert_array_equal(trimmed.keypoints_px, seed.keypoints_px[:45])


def test_a_seed_shorter_than_the_window_is_returned_unchanged() -> None:
    seed = _motion_seed(frames=20)
    assert seed.trim_swing_window(1.5) is seed


def test_peak_motion_ignores_unobserved_landmarks() -> None:
    seed = _motion_seed()
    kp, conf = seed.keypoints_px.copy(), seed.confidence.copy()
    kp[100:, 1, 0] += 500.0
    conf[100:, 1] = 0.0
    seed = replace(seed, keypoints_px=kp, confidence=conf)
    assert seed.peak_motion_frame() == 60


def test_trim_refuses_a_seed_with_no_observations() -> None:
    seed = _motion_seed()
    blind = replace(seed, confidence=np.zeros_like(seed.confidence))
    with pytest.raises(Exception, match="observed"):
        blind.trim_swing_window(1.5)


@pytest.mark.parametrize("window_s", [1.49, 2.01, 0.0, float("nan")])
def test_trim_window_must_stay_between_1_5_and_2_seconds(window_s: float) -> None:
    with pytest.raises(Exception, match="window_s"):
        _motion_seed().trim_swing_window(window_s)


def test_the_default_window_stays_inside_the_swing_band() -> None:
    trimmed = _motion_seed().trim_swing_window()
    assert 45 <= trimmed.frames <= 60


def test_a_forged_preview_badge_is_refused() -> None:
    seed = _motion_seed(frames=20)
    with pytest.raises(Exception, match="model_scenario"):
        replace(seed, provenance_tag="observed")
    with pytest.raises(Exception, match="authoritative"):
        replace(seed, authoritative=True)


def test_preview_seed_shape_fps_and_confidence_are_checked() -> None:
    seed = _motion_seed(frames=20)
    with pytest.raises(Exception, match="keypoints_px"):
        replace(seed, keypoints_px=seed.keypoints_px[:, :1])
    with pytest.raises(Exception, match="confidence"):
        replace(seed, confidence=seed.confidence * 2.0)
    with pytest.raises(Exception, match="fps"):
        replace(seed, fps=0.0)
