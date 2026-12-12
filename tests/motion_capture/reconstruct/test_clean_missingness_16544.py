"""Clean fit missingness and strict JSON contracts."""

import json
from typing import Any

import numpy as np
import pytest

from src.motion_capture.reconstruct import clean
from src.motion_capture.reconstruct.bundle import (
    compact_frames,
    observations_from_views,
)
from src.motion_capture.reconstruct.temporal import SmootherOptions

pytestmark = pytest.mark.unit


def _view() -> dict[str, Any]:
    payload = {
        "view": "a",
        "fps": 30,
        "frames_total": 5,
        "detector_layout": {"keypoint_names": ["mid_hip", "neck"]},
        "frames": [
            {
                "time_s": t / 30,
                "keypoints_px": [[0.0, 0.0], [10.0, np.nan if t >= 2 else 20.0]],
                "confidence": [1.0, 1.0],
            }
            for t in range(5)
        ],
    }
    return clean.clean_view(
        payload, SmootherOptions(acceleration_sigma=100.0, measurement_sigma=2.0)
    )[0]


def test_origin_and_missing_joint_roundtrip() -> None:
    view = _view()
    for row in json.loads(json.dumps(view, allow_nan=False))["frames"]:
        assert row["clean_schema_version"] == "clean_view_v2"
        assert row["fit_observed_mask"] == [True, False]
        assert row["fit_px"] == [[0.0, 0.0], [None, None]]
        sigma, missing = row["fit_uncertainty_px"]
        assert sigma > 0 and missing is None
        assert np.isnan(np.asarray(row["fit_px"], float)[1]).all()
        assert np.isnan(np.asarray(row["fit_uncertainty_px"], float)[1])
    obs, _ = compact_frames(observations_from_views({"a": view, "b": view}, ["a", "b"]))
    # Option A of panel th_df01631ca50d: the bundle reads the raw detections, so
    # a slot the cleaner could not fit is gated out by confidence instead of
    # being replaced by the fit, and no per-detection sigma is attached.
    assert (obs.confidence[:, :, 1] == 0).all()
    assert obs.sigma_px is None
    np.testing.assert_allclose(obs.pixels[0, 0, 1], [10.0, 20.0])
    assert np.isnan(obs.pixels[0, 2, 1]).all()
    assert np.isfinite(obs.pixels[obs.confidence > 0]).all()


@pytest.mark.parametrize(
    ("joint", "value"),
    [(1, 0.0), (1, 2.0), (0, False), (0, None), (0, -1.0), (0, np.inf)],
)
def test_invalid_uncertainty(joint: int, value: object) -> None:
    view = _view()
    row = view["frames"][0]
    row["fit_uncertainty_px"][joint] = value
    with pytest.raises(ValueError):
        clean.validate_clean_frame(row)
    with pytest.raises(ValueError):
        observations_from_views({"a": view, "b": view}, ["a", "b"])


def test_legacy_zero_pair_rejected() -> None:
    view = _view()
    view.pop("schema_version")
    row = view["frames"][0]
    row.pop("fit_observed_mask", None)
    row.pop("clean_schema_version", None)
    row["fit_px"][1] = [0.0, 0.0]
    row["fit_uncertainty_px"][1] = 0.0
    with pytest.raises(ValueError):
        observations_from_views({"a": view, "b": view}, ["a", "b"])


def test_mask_contracts() -> None:
    fit = np.zeros((3, 2, 2))
    unc = np.ones((3, 2))
    for coords, sigma in [
        (fit.astype(bool), unc),
        (fit, unc.astype(bool)),
        (fit, unc[:1]),
        (fit, unc * 0),
    ]:
        with pytest.raises(ValueError):
            clean._fit_mask(coords, sigma)
    row = _view()["frames"][0]
    row["fit_px"][1] = [0.0, 0.0]
    with pytest.raises(ValueError, match="unobserved"):
        clean.validate_clean_frame(row)


def test_raw_coordinates_survive_rounded_time_collision() -> None:
    view = _view()
    first, second = view["frames"][:2]
    first["time_s"] = second["time_s"]
    first["keypoints_px"][0] = [1.0, 2.0]
    cleaned, _ = clean.clean_view(
        view, SmootherOptions(acceleration_sigma=100.0, measurement_sigma=2.0)
    )
    assert cleaned["frames"][0]["keypoints_px"][0] == [1.0, 2.0]
