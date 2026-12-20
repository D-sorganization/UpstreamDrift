"""DbC + forged-record verifier tests for the #13991 scaling gate (slice 3119)."""

from __future__ import annotations

import json
from typing import Callable

import pytest

from src.engines.physics_engines.opensim.python.tour_matching.scale import (
    estimate_segment_scales,
)
from src.engines.physics_engines.opensim.python.tour_matching.scaling_check import (
    ScalingBounds,
    ScalingCheckMetrics,
    SegmentCheck,
    run_scaling_check,
    verify_scaling_check_metrics,
    write_scaling_check,
)
from tests.opensim.test_segment_scale import _synthetic_capture

pytestmark = pytest.mark.unit

CAPTURE_SHA = "a" * 64

# A Python int beyond the float range: float(value) raises OverflowError.
OVERFLOWING_INT = 10**400
SEGMENT_FLOATS = (
    "scale_factor",
    "measured_length_m",
    "nominal_length_m",
    "rigid_residual_m",
)
BOUNDS_FLOATS = ("scale_factor_min", "scale_factor_max", "rigid_residual_max_m")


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
        update={"segments": {**metrics.segments, "humerus_r": seg}}
    )
    with pytest.raises(ValueError, match="humerus_r"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_forged_scale_factor(nominal: dict[str, float]) -> None:
    metrics = _metrics(1.0, nominal)
    seg = metrics.segments["tibia_r"].model_copy(update={"scale_factor": 9.9})
    forged = metrics.model_copy(
        update={"segments": {**metrics.segments, "tibia_r": seg}}
    )
    with pytest.raises(ValueError, match="tibia_r"):
        verify_scaling_check_metrics(forged)


def test_verify_rejects_forged_reasons(nominal: dict[str, float]) -> None:
    metrics = _metrics(1.46, nominal)
    seg = metrics.segments["humerus_r"].model_copy(update={"reasons": []})
    forged = metrics.model_copy(
        update={"segments": {**metrics.segments, "humerus_r": seg}}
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


# --- B1: overflowing integers surface as ValueError, never OverflowError -----


@pytest.mark.parametrize("field", BOUNDS_FLOATS)
def test_bounds_reject_overflowing_int(field: str) -> None:
    kwargs: dict[str, object] = {
        "scale_factor_min": 0.85,
        "scale_factor_max": 1.15,
        "rigid_residual_max_m": 0.01,
    }
    kwargs[field] = OVERFLOWING_INT
    with pytest.raises(ValueError, match="finite real number"):
        ScalingBounds(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", SEGMENT_FLOATS)
def test_segment_check_rejects_overflowing_int(field: str) -> None:
    kwargs: dict[str, object] = {
        "scale_factor": 1.0,
        "measured_length_m": 0.3,
        "nominal_length_m": 0.3,
        "rigid_residual_m": 0.0,
        "provenance": "synthetic",
        "plausible": True,
        "reasons": [],
    }
    kwargs[field] = OVERFLOWING_INT
    with pytest.raises(ValueError, match="finite real number"):
        SegmentCheck(**kwargs)  # type: ignore[arg-type]


_JSON_FIELDS: tuple[tuple[str, ...], ...] = (
    ("bounds", "scale_factor_max"),
    ("bounds", "rigid_residual_max_m"),
    *((("segments", "tibia_r", field)) for field in SEGMENT_FLOATS),
)


@pytest.mark.parametrize("path", _JSON_FIELDS, ids=lambda path: "-".join(path))
def test_model_validate_json_rejects_overflowing_int(
    path: tuple[str, ...], nominal: dict[str, float]
) -> None:
    payload = _metrics(1.0, nominal).model_dump(mode="json")
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = OVERFLOWING_INT
    with pytest.raises(ValueError, match="finite real number"):
        ScalingCheckMetrics.model_validate_json(json.dumps(payload))


def test_estimate_rejects_overflowing_nominal_length() -> None:
    with pytest.raises(ValueError, match="positive finite"):
        estimate_segment_scales(
            _synthetic_capture(), nominal_lengths_m={"tibia_r": OVERFLOWING_INT}
        )


# --- B2: verifier re-validates forged post-construction records --------------


def _set_segment(metrics: ScalingCheckMetrics, field: str, value: object) -> None:
    object.__setattr__(metrics.segments["tibia_r"], field, value)


def _set_bounds(metrics: ScalingCheckMetrics, field: str, value: object) -> None:
    object.__setattr__(metrics.bounds, field, value)


_FORGERIES: list[tuple[str, Callable[[ScalingCheckMetrics], None]]] = [
    ("residual-nan", lambda m: _set_segment(m, "rigid_residual_m", float("nan"))),
    ("residual-inf", lambda m: _set_segment(m, "rigid_residual_m", float("inf"))),
    ("residual-str", lambda m: _set_segment(m, "rigid_residual_m", "0.0")),
    ("scale-factor-nan", lambda m: _set_segment(m, "scale_factor", float("nan"))),
    (
        "measured-length-inf",
        lambda m: _set_segment(m, "measured_length_m", float("inf")),
    ),
    (
        "measured-length-overflow-int",
        lambda m: _set_segment(m, "measured_length_m", OVERFLOWING_INT),
    ),
    ("nominal-length-zero", lambda m: _set_segment(m, "nominal_length_m", 0.0)),
    ("reasons-none", lambda m: _set_segment(m, "reasons", None)),
    (
        "bounds-residual-max-inf",
        lambda m: _set_bounds(m, "rigid_residual_max_m", float("inf")),
    ),
    (
        "bounds-scale-max-nan",
        lambda m: _set_bounds(m, "scale_factor_max", float("nan")),
    ),
    ("bounds-scale-min-zero", lambda m: _set_bounds(m, "scale_factor_min", 0.0)),
    ("metrics-bounds-str", lambda m: object.__setattr__(m, "bounds", "wide")),
    (
        "metrics-failed-segments-none",
        lambda m: object.__setattr__(m, "failed_segments", None),
    ),
    ("metrics-segments-none", lambda m: object.__setattr__(m, "segments", None)),
]

_FORGE_IDS = [name for name, _ in _FORGERIES]
_FORGE_FUNCS = [forge for _, forge in _FORGERIES]


@pytest.mark.parametrize("forge", _FORGE_FUNCS, ids=_FORGE_IDS)
def test_verify_rejects_post_construction_forgery(
    forge: Callable[[ScalingCheckMetrics], None], nominal: dict[str, float]
) -> None:
    metrics = _metrics(1.0, nominal)
    forge(metrics)
    with pytest.raises(ValueError):
        verify_scaling_check_metrics(metrics)


@pytest.mark.parametrize("forge", _FORGE_FUNCS, ids=_FORGE_IDS)
def test_write_refuses_post_construction_forgery(
    forge: Callable[[ScalingCheckMetrics], None], nominal: dict[str, float], tmp_path
) -> None:
    metrics = _metrics(1.0, nominal)
    forge(metrics)
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        write_scaling_check(metrics, out, ud_commit="1" * 40)
    assert not out.exists()
