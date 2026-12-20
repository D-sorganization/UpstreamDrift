"""DbC + forged-record verifier tests for the #13991 scaling gate (slice 3119)."""

from __future__ import annotations

import pytest

from src.engines.physics_engines.opensim.python.tour_matching.scale import (
    estimate_segment_scales,
)
from src.engines.physics_engines.opensim.python.tour_matching.scaling_check import (
    ScalingBounds,
    SegmentCheck,
    run_scaling_check,
    verify_scaling_check_metrics,
    write_scaling_check,
)
from tests.opensim.test_segment_scale import _synthetic_capture

pytestmark = pytest.mark.unit

CAPTURE_SHA = "a" * 64


@pytest.fixture(scope="module")
def nominal() -> dict[str, float]:
    return estimate_segment_scales(_synthetic_capture()).measured_lengths_m


def _metrics(scale: float, nominal: dict[str, float]):
    return run_scaling_check(
        _synthetic_capture(scale=scale),
        capture_sha256=CAPTURE_SHA,
        nominal_lengths_m=nominal,
    )


# --- verifier: honest records pass, forged records fail ----------------------


def test_verify_accepts_honest_pass_and_fail(nominal: dict[str, float]) -> None:
    assert verify_scaling_check_metrics(_metrics(1.0, nominal)).verdict == "pass"
    assert verify_scaling_check_metrics(_metrics(1.46, nominal)).verdict == "fail"


def test_verify_rejects_forged_verdict(nominal: dict[str, float]) -> None:
    forged = _metrics(1.46, nominal).model_copy(update={"verdict": "pass"})
    with pytest.raises(ValueError, match="verdict"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_forged_failed_segments(nominal: dict[str, float]) -> None:
    forged = _metrics(1.46, nominal).model_copy(update={"failed_segments": []})
    with pytest.raises(ValueError, match="failed_segments"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_forged_plausible_flag(nominal: dict[str, float]) -> None:
    metrics = _metrics(1.46, nominal)
    seg = metrics.segments["humerus_r"].model_copy(update={"plausible": True})
    forged = metrics.model_copy(
        update={
            **metrics.model_dump(),
            "segments": {**metrics.segments, "humerus_r": seg},
        }
    )
    with pytest.raises(ValueError, match="humerus_r"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_forged_scale_factor(nominal: dict[str, float]) -> None:
    metrics = _metrics(1.0, nominal)
    seg = metrics.segments["tibia_r"].model_copy(update={"scale_factor": 9.9})
    forged = metrics.model_copy(
        update={
            **metrics.model_dump(),
            "segments": {**metrics.segments, "tibia_r": seg},
        }
    )
    with pytest.raises(ValueError, match="tibia_r"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_forged_reasons(nominal: dict[str, float]) -> None:
    metrics = _metrics(1.46, nominal)
    seg = metrics.segments["humerus_r"].model_copy(update={"reasons": []})
    forged = metrics.model_copy(
        update={
            **metrics.model_dump(),
            "segments": {**metrics.segments, "humerus_r": seg},
        }
    )
    with pytest.raises(ValueError, match="humerus_r"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_wrong_type() -> None:
    with pytest.raises(ValueError, match="ScalingCheckMetrics"):
        verify_scaling_check_metrics({"verdict": "pass"})  # type: ignore[arg-type]


def test_write_refuses_forged_metrics(tmp_path, nominal: dict[str, float]) -> None:
    forged = _metrics(1.46, nominal).model_copy(update={"verdict": "pass"})
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="verdict"):
        write_scaling_check(forged, out, ud_commit="1" * 40)
    assert not list(out.glob("*.json")) if out.exists() else True


# --- DbC: ScalingBounds / SegmentCheck reject bad input ----------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "scale_factor_min": True,
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": float("nan"),
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": 0.85,
            "scale_factor_max": float("inf"),
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": "0.85",
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": 0.0,
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": -0.5,
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": 1.2,
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": 0.01,
        },
        {
            "scale_factor_min": 0.85,
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": -0.01,
        },
        {
            "scale_factor_min": 0.85,
            "scale_factor_max": 1.15,
            "rigid_residual_max_m": float("nan"),
        },
    ],
)
def test_bounds_reject_bad_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ScalingBounds(**kwargs)


@pytest.mark.parametrize(
    "bad", [True, float("nan"), float("inf"), 0.0, -1.0, "1.0", None]
)
def test_segment_check_rejects_bad_scale_factor(bad) -> None:
    with pytest.raises(ValueError):
        SegmentCheck(
            scale_factor=bad,  # type: ignore[arg-type]
            measured_length_m=0.3,
            nominal_length_m=0.3,
            rigid_residual_m=0.0,
            provenance="synthetic",
            plausible=True,
            reasons=[],
        )


# --- DbC: entry points reject wrong types ------------------------------------


@pytest.mark.parametrize("bad_sha", [123, None, True, b"a" * 64, 1.5])
def test_run_rejects_non_string_sha(bad_sha, nominal: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="capture_sha256"):
        run_scaling_check(
            _synthetic_capture(),
            capture_sha256=bad_sha,
            nominal_lengths_m=nominal,  # type: ignore[arg-type]
        )


def test_run_rejects_non_bounds(nominal: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="bounds"):
        run_scaling_check(
            _synthetic_capture(),
            capture_sha256=CAPTURE_SHA,
            nominal_lengths_m=nominal,
            bounds="wide",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "0.4", None, 1 + 2j])
def test_estimate_rejects_bad_nominal_length(bad) -> None:
    with pytest.raises(ValueError, match="positive finite"):
        estimate_segment_scales(
            _synthetic_capture(), nominal_lengths_m={"tibia_r": bad}
        )


@pytest.mark.parametrize("bad_frames", [True, 0, -1, 1.5, "20", None, float("nan")])
def test_estimate_rejects_bad_evaluation_frames(bad_frames) -> None:
    with pytest.raises(ValueError, match="evaluation_frames"):
        estimate_segment_scales(_synthetic_capture(), evaluation_frames=bad_frames)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_capture", [None, "capture", 42, []])
def test_estimate_rejects_non_capture(bad_capture) -> None:
    with pytest.raises(ValueError, match="TourCapture"):
        estimate_segment_scales(bad_capture)  # type: ignore[arg-type]
