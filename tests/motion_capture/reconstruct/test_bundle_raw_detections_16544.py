"""Option A of Expert Panel th_df01631ca50d: the bundle fits raw detections.

The cleaned-view contract of #16544 must not turn bundle adjustment into a
consumer of the temporal smoother. ``fit_px`` and ``fit_uncertainty_px`` stay
diagnostics: the reprojection term keeps the detector's own coordinates with
its ``sqrt(confidence)`` weight, ``fit_observed_mask`` only decides which
detections count as observed, and a cleaned view written under the legacy
``view-observations-clean/1.0.0`` schema fails with a regeneration hint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, clean, look_at
from src.motion_capture.reconstruct import bundle as b
from src.motion_capture.reconstruct.bundle import observations_from_views
from src.motion_capture.reconstruct.cameras import intrinsics_from_fov
from src.motion_capture.reconstruct.temporal import SmootherOptions

pytestmark = pytest.mark.unit

CAM_POSITIONS = np.array([[0.0, 0.0, 3.0], [-3.0, 0.0, 0.0], [2.0, 2.0, 3.0]])
JOINT_NAMES = ["mid_hip", "neck"]
LENGTHS = {"neck": 0.4}
FPS = 30.0
FRAMES = 6


def _cameras() -> list[PinholeCamera]:
    matrix = intrinsics_from_fov(640, 480, 60.0)
    return [
        PinholeCamera(str(i), matrix, look_at(p, np.zeros(3)), p, (640, 480))
        for i, p in enumerate(CAM_POSITIONS)
    ]


def _truth_m() -> np.ndarray:
    """A short translating track so the smoother fit cannot equal the detections."""
    joints = np.zeros((FRAMES, len(JOINT_NAMES), 3))
    joints[:, 1, 0] = 0.02 * np.arange(FRAMES)
    joints[:, 1, 1] = 0.4 + 0.015 * np.arange(FRAMES)
    return joints


def _views(
    *, confidence: float = 0.81, never_observed: bool = False
) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    """Cleaned per-view payloads plus the raw detections that produced them."""
    rng = np.random.default_rng(16544)
    truth = _truth_m()
    views: dict[str, dict[str, Any]] = {}
    raw = np.zeros((len(CAM_POSITIONS), FRAMES, len(JOINT_NAMES), 2))
    for c, cam in enumerate(_cameras()):
        projected, in_front = cam.project(truth.reshape(-1, 3))
        assert in_front.all()
        detections = projected.reshape(FRAMES, len(JOINT_NAMES), 2) + rng.normal(
            0.0, 4.0, (FRAMES, len(JOINT_NAMES), 2)
        )
        raw[c] = detections
        frames: list[dict[str, Any]] = []
        for t in range(FRAMES):
            conf = [confidence, confidence]
            coords: list[list[float | None]] = [
                [float(x), float(y)] for x, y in detections[t]
            ]
            if never_observed:
                conf[1] = 0.0
                coords[1] = [None, None]
                raw[c, t, 1] = np.nan
            frames.append(
                {"time_s": t / FPS, "keypoints_px": coords, "confidence": conf}
            )
        views[cam.camera_id] = {
            "view": cam.camera_id,
            "fps": FPS,
            "frames_total": FRAMES,
            "detector_layout": {"keypoint_names": list(JOINT_NAMES)},
            "frames": frames,
        }
    options = SmootherOptions(acceleration_sigma=100.0, measurement_sigma=2.0)
    cleaned = {
        cid: clean.clean_view(payload, options)[0] for cid, payload in views.items()
    }
    return cleaned, raw


def _problem(obs: b.Observations, options: b.BundleOptions) -> b._Problem:
    start = b.initial_joints(_cameras(), obs, gate_px=options.gate_px)
    return b._Problem(
        _cameras(), obs, start, LENGTHS, LENGTHS, options, list(JOINT_NAMES)
    )


def test_bundle_reads_raw_detections_not_the_smoothed_fit() -> None:
    views, raw = _views()
    obs = observations_from_views(views, [cam.camera_id for cam in _cameras()])
    retained = obs.confidence > 0
    assert retained.any()
    np.testing.assert_allclose(obs.pixels[retained], raw[retained])
    fit = np.asarray(
        [[row["fit_px"] for row in views[cid]["frames"]] for cid in sorted(views)],
        dtype=float,
    )
    assert np.nanmax(np.abs(fit - raw)[retained]) > 0.2, "fixture cannot distinguish"
    assert not np.allclose(obs.pixels[retained], fit[retained])


def test_cleaned_view_carries_no_inverse_variance_pixel_weights() -> None:
    views, _ = _views()
    obs = observations_from_views(views, [cam.camera_id for cam in _cameras()])
    assert obs.sigma_px is None
    options = b.BundleOptions(max_iterations=2)
    problem = _problem(obs, options)
    retained = problem.mask
    np.testing.assert_allclose(
        problem.weights[retained], np.sqrt(obs.confidence[retained])
    )
    unc = np.asarray(
        [
            [row["fit_uncertainty_px"] for row in views[cid]["frames"]]
            for cid in sorted(views)
        ],
        dtype=float,
    )
    assert (
        np.nanmax(np.abs(options.sigma_px / unc - np.sqrt(obs.confidence))[retained])
        > 0.05
    ), "sqrt(confidence) and 1/fit_uncertainty must not coincide in this fixture"


def test_unobserved_slots_are_gated_out_before_residual_assembly() -> None:
    views, _ = _views(never_observed=True)
    obs = observations_from_views(views, [cam.camera_id for cam in _cameras()])
    assert (obs.confidence[:, :, 1] == 0).all()
    assert np.isnan(obs.pixels[:, :, 1]).all()
    options = b.BundleOptions(max_iterations=2)
    problem = _problem(obs, options)
    assert not problem.mask[:, :, 1].any()
    assert np.isfinite(problem.weights[problem.mask]).all()
    residual = problem.residuals(problem.x0)
    expected = (
        2 * int(problem.mask.sum())
        + len(problem.segments) * problem.n_t
        + len(problem.segments)
        + len(problem.sym)
        + (1 if problem.anchor is not None else 0)
        + len(problem.measured)
    )
    assert residual.size == expected
    assert np.isfinite(residual).all()
    assert np.isfinite(problem.jacobian(problem.x0).data).all()


def test_non_finite_detection_with_positive_confidence_is_not_retained() -> None:
    views, _ = _views()
    row = views["0"]["frames"][2]
    row["confidence"][0] = 1.0
    row["keypoints_px"][0] = [None, None]
    row["fit_observed_mask"][0] = True
    obs = observations_from_views(views, [cam.camera_id for cam in _cameras()])
    assert obs.confidence[0, 2, 0] == 0.0
    assert np.isfinite(obs.pixels[obs.confidence > 0]).all()


def test_legacy_cleaned_view_fails_and_names_the_replacement_schema() -> None:
    views, _ = _views()
    payload = views["0"]
    payload.pop("clean_schema_version", None)
    payload["schema_version"] = "view-observations-clean/1.0.0"
    for row in payload["frames"]:
        row.pop("clean_schema_version", None)
        row.pop("fit_observed_mask", None)
    with pytest.raises(ValueError, match="clean_view_v2"):
        observations_from_views(views, [cam.camera_id for cam in _cameras()])
