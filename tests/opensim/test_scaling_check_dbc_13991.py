"""DbC + forged-record verifier tests for the #13991 scaling gate (slice 3119)."""

from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import unicodedata
from typing import Callable

import numpy as np
import pytest


from src.engines.physics_engines.opensim.python.tour_matching import scaling_check
from src.engines.physics_engines.opensim.python.tour_matching.scale import (
    SEGMENT_DEFINITIONS,
    estimate_segment_scales,
)
from src.engines.physics_engines.opensim.python.tour_matching.scaling_check import (
    DEFAULT_BOUNDS,
    MANIFEST_NAME,
    METRICS_NAME,
    ScalingBounds,
    ScalingCheckMetrics,
    SegmentCheck,
    _require_real_number,
    run_scaling_check,
    verify_scaling_check_metrics,
    write_scaling_check,
)
from src.shared.python.evidence_integrity.validators import EMPTY_FILE_SHA256
from src.shared.python.motion_matching.tour_capture_contract import TourCapture
from tests.opensim.test_segment_scale import _synthetic_capture

pytestmark = pytest.mark.unit

CAPTURE_SHA = "a" * 64
CREATED_AT = "2026-11-04T04:00:00Z"
UD_COMMIT = "1" * 40

# A Python int beyond the float range: float(value) raises OverflowError.
OVERFLOWING_INT = 10**400
SEGMENT_FLOATS = (
    "scale_factor",
    "measured_length_m",
    "nominal_length_m",
    "rigid_residual_m",
)
BOUNDS_FLOATS = ("scale_factor_min", "scale_factor_max", "rigid_residual_max_m")
_SEGMENT_KWARGS: dict[str, object] = {
    "scale_factor": 1.0,
    "measured_length_m": 0.3,
    "nominal_length_m": 0.3,
    "rigid_residual_m": 0.0,
    "provenance": "synthetic",
    "plausible": True,
    "reasons": [],
}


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
    assert not (out / METRICS_NAME).exists()
    assert not (out / MANIFEST_NAME).exists()


# --- DbC: ScalingBounds / SegmentCheck reject bad input ----------------------


_BOUNDS_BASE: dict[str, object] = {
    "scale_factor_min": 0.85,
    "scale_factor_max": 1.15,
    "rigid_residual_max_m": 0.01,
}


@pytest.mark.parametrize("field", BOUNDS_FLOATS)
@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), "0.85", -0.5])
def test_bounds_reject_bad_values(field: str, bad: object) -> None:
    with pytest.raises(ValueError):
        ScalingBounds(**{**_BOUNDS_BASE, field: bad})


def test_bounds_reject_disordering_and_negative_residual_ceiling() -> None:
    for field, bad in (
        ("scale_factor_min", 1.2),
        ("scale_factor_min", 0.0),
        ("rigid_residual_max_m", -0.01),
    ):
        with pytest.raises(ValueError):
            ScalingBounds(**{**_BOUNDS_BASE, field: bad})
    assert ScalingBounds(**{**_BOUNDS_BASE, "rigid_residual_max_m": 0.0})


@pytest.mark.parametrize(
    "bad", [True, float("nan"), float("inf"), 0.0, -1.0, "1.0", None]
)
def test_segment_check_rejects_bad_scale_factor(bad: object) -> None:
    with pytest.raises(ValueError):
        SegmentCheck(**{**_SEGMENT_KWARGS, "scale_factor": bad})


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
    with pytest.raises(ValueError, match="finite real number"):
        ScalingBounds(**{**_BOUNDS_BASE, field: OVERFLOWING_INT})


@pytest.mark.parametrize("field", SEGMENT_FLOATS)
def test_segment_check_rejects_overflowing_int(field: str) -> None:
    with pytest.raises(ValueError, match="finite real number"):
        SegmentCheck(**{**_SEGMENT_KWARGS, field: OVERFLOWING_INT})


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


# --- P0-1: bounds ceiling pin + canonical segment set -----------------------

WIDE_BOUNDS = ScalingBounds(
    scale_factor_min=0.05, scale_factor_max=25.0, rigid_residual_max_m=5.0
)


def _widened(nominal: dict[str, float], scale: float = 10.0) -> ScalingCheckMetrics:
    """A record that is self-consistent for its own widened bounds, not for #13991."""
    return run_scaling_check(
        _synthetic_capture(scale=scale),
        capture_sha256=CAPTURE_SHA,
        nominal_lengths_m=nominal,
        bounds=WIDE_BOUNDS,
    )


def test_verify_and_write_reject_self_consistent_widened_bounds(
    nominal: dict[str, float], tmp_path
) -> None:
    forged = _widened(nominal)
    assert forged.verdict == "pass"
    assert forged.bounds.scale_factor_max > DEFAULT_BOUNDS.scale_factor_max
    with pytest.raises(ValueError, match="bounds"):
        verify_scaling_check_metrics(forged)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="bounds"):
        write_scaling_check(forged, out, ud_commit=UD_COMMIT)
    assert not (out / METRICS_NAME).exists()


def test_verify_honours_an_explicit_expected_bounds_ceiling(
    nominal: dict[str, float],
) -> None:
    widened = _widened(nominal, scale=1.0)
    assert verify_scaling_check_metrics(widened, expected_bounds=WIDE_BOUNDS).verdict
    with pytest.raises(ValueError, match="bounds"):
        verify_scaling_check_metrics(widened)


@pytest.mark.parametrize("mutate", ["drop", "phantom"])
def test_verify_rejects_non_canonical_segment_set(
    nominal: dict[str, float], mutate: str
) -> None:
    metrics = _metrics(1.0, nominal)
    segments = dict(metrics.segments)
    if mutate == "drop":
        del segments["torso"]
    else:
        segments["phantom_segment"] = metrics.segments["torso"]
    forged = metrics.model_copy(update={"segments": segments})
    assert set(forged.segments) != set(SEGMENT_DEFINITIONS)
    with pytest.raises(ValueError, match="canonical"):
        verify_scaling_check_metrics(forged)


# --- P0-2: digest strictness and exact concrete types ----------------------


@pytest.mark.parametrize(
    "bad_digest",
    [EMPTY_FILE_SHA256, EMPTY_FILE_SHA256.upper(), "a" * 63, "g" * 64, None],
)
def test_metrics_reject_noncanonical_capture_digest(
    bad_digest: object, nominal: dict[str, float]
) -> None:
    payload = _metrics(1.0, nominal).model_dump(mode="json")
    payload["capture_sha256"] = bad_digest
    with pytest.raises(ValueError):
        ScalingCheckMetrics.model_validate(payload)


@pytest.mark.parametrize("bad_digest", [EMPTY_FILE_SHA256, "A" * 64])
def test_run_rejects_noncanonical_capture_digest(
    bad_digest: str, nominal: dict[str, float]
) -> None:
    with pytest.raises(ValueError, match="capture_sha256"):
        run_scaling_check(
            _synthetic_capture(),
            capture_sha256=bad_digest,
            nominal_lengths_m=nominal,
        )


class _SneakyStr(str):
    """str subclass whose comparisons a forger can hook."""


class _SneakyBounds(ScalingBounds):
    """ScalingBounds subclass that reports benign values when dumped."""

    def model_dump(self, **kwargs: object) -> dict:
        return DEFAULT_BOUNDS.model_dump()


class _SneakyMetrics(ScalingCheckMetrics):
    """Metrics subclass that can substitute a benign record when dumped."""

    def model_dump(self, **kwargs: object) -> dict:
        return {}


def test_verify_rejects_record_and_bounds_subclass_spoofs(
    nominal: dict[str, float],
) -> None:
    metrics = _metrics(1.0, nominal)
    wide = _SneakyBounds(
        scale_factor_min=0.05, scale_factor_max=25.0, rigid_residual_max_m=5.0
    )
    with pytest.raises(ValueError, match="exact ScalingBounds"):
        verify_scaling_check_metrics(metrics.model_copy(update={"bounds": wide}))
    with pytest.raises(ValueError, match="exact ScalingCheckMetrics"):
        verify_scaling_check_metrics(_SneakyMetrics(**metrics.model_dump()))


def test_verify_rejects_str_subclass_digest(nominal: dict[str, float]) -> None:
    forged = _metrics(1.0, nominal).model_copy(
        update={"capture_sha256": _SneakyStr(CAPTURE_SHA)}
    )
    with pytest.raises(ValueError, match="plain str"):
        verify_scaling_check_metrics(forged)


def test_segment_check_rejects_str_subclass_provenance() -> None:
    with pytest.raises(ValueError, match="plain str"):
        SegmentCheck(**{**_SEGMENT_KWARGS, "provenance": _SneakyStr("synthetic")})


# --- P1-1: cyclic containers fail closed as ValueError, never RecursionError


def _cyclic() -> list:
    cyc: list = []
    cyc.append(cyc)
    return cyc


_CYCLIC_FORGERIES: list[tuple[str, Callable[[ScalingCheckMetrics], None]]] = [
    (
        "reasons",
        lambda m: object.__setattr__(m.segments["tibia_r"], "reasons", _cyclic()),
    ),
    ("failed_segments", lambda m: object.__setattr__(m, "failed_segments", _cyclic())),
    ("segments", lambda m: object.__setattr__(m, "segments", _cyclic())),
]


@pytest.mark.parametrize(
    "forge", [fn for _, fn in _CYCLIC_FORGERIES], ids=[n for n, _ in _CYCLIC_FORGERIES]
)
def test_cyclic_containers_fail_closed(
    nominal: dict[str, float], forge: Callable[..., None], tmp_path
) -> None:
    metrics = _metrics(1.0, nominal)
    forge(metrics)
    with pytest.raises(ValueError) as info:
        verify_scaling_check_metrics(metrics)
    assert not isinstance(info.value, RecursionError)
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        write_scaling_check(metrics, out, ud_commit=UD_COMMIT)
    assert not out.exists()


# --- P1-2: strict scalar types, reason hygiene, canonical segment keys


@pytest.mark.parametrize(
    "bad", [np.bool_(True), Fraction(1, 3), complex(1, 0), np.array(1.0), "1.0"]
)
def test_require_real_number_rejects_non_plain_reals(bad: object) -> None:
    with pytest.raises(ValueError, match="finite real number") as info:
        _require_real_number(bad, "measured_length_m")
    assert not isinstance(info.value, TypeError)


@pytest.mark.parametrize(
    "good", [1, 1.0, np.int64(3), np.float64(1.0), np.float32(0.5)]
)
def test_require_real_number_accepts_numeric_scalars(good: object) -> None:
    assert float(_require_real_number(good, "scale_factor")) == float(good)


@pytest.mark.parametrize(
    "bad_reason", ["", "   ", "\ud800", "ok\udfff", 1, None, _SneakyStr("why")]
)
def test_segment_check_rejects_unpublishable_reasons(bad_reason: object) -> None:
    with pytest.raises(ValueError):
        SegmentCheck(**{**_SEGMENT_KWARGS, "reasons": [bad_reason]})


@pytest.mark.parametrize(
    "bad_key", ["tibia_r ", " tibia_r", "femur_r\u00a0", "humerus_r\n", "TORSO"]
)
def test_estimate_rejects_non_canonical_nominal_key(bad_key: str) -> None:
    with pytest.raises(ValueError, match="canonical"):
        estimate_segment_scales(_synthetic_capture(), nominal_lengths_m={bad_key: 0.43})


def test_segment_definition_keys_are_canonical() -> None:
    for key in SEGMENT_DEFINITIONS:
        assert type(key) is str
        assert key == unicodedata.normalize("NFKC", key).strip()


def test_estimate_relies_on_tour_capture_frame_invariants() -> None:
    """TourCapture pins frames>=1, (frames,labels,3) shape and finite valid points."""
    with pytest.raises(ValueError, match="finite"):
        TourCapture(
            time_s=np.zeros(1),
            labels=("tibia_r",),
            points_m=np.full((1, 1, 3), np.nan),
            valid=np.ones((1, 1), dtype=bool),
        )


# --- P1-3: newline parity and all-or-nothing publication


def test_write_publishes_lf_only_artifacts_atomically(
    nominal: dict[str, float], tmp_path
) -> None:
    metrics_path, manifest_path = write_scaling_check(
        _metrics(1.0, nominal), tmp_path, ud_commit=UD_COMMIT, created_at=CREATED_AT
    )
    for path in (metrics_path, manifest_path):
        raw = path.read_bytes()
        assert b"\r" not in raw, path.name
        assert raw.endswith(b"\n"), path.name
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [METRICS_NAME, MANIFEST_NAME]
    )


def test_write_rolls_back_metrics_when_manifest_swap_fails(
    nominal: dict[str, float], tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    swaps: list[object] = []
    real_replace = os.replace

    def flaky(src, dst):  # type: ignore[no-untyped-def]
        swaps.append(dst)
        if len(swaps) == 2:
            raise OSError("simulated device failure")
        return real_replace(src, dst)

    monkeypatch.setattr(scaling_check.os, "replace", flaky)
    with pytest.raises(OSError, match="simulated device failure"):
        write_scaling_check(
            _metrics(1.0, nominal), out, ud_commit=UD_COMMIT, created_at=CREATED_AT
        )
    assert not (out / METRICS_NAME).exists()
    assert not (out / MANIFEST_NAME).exists()
    assert list(out.glob("*.tmp")) == []


# --- P2-2: scale-factor precondition survives optimized bytecode


def test_scale_factor_precondition_holds_when_contracts_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``python -O`` sets DBC_LEVEL off; input validation must still raise (#16957)."""
    import src.shared.python.contracts as contracts
    from src.engines.physics_engines.opensim.python.tour_matching.segment_scaling import (
        _require_scale_factors,
    )

    monkeypatch.setattr(contracts._ContractState, "level", contracts.ContractLevel.OFF)
    for bad, reason in (
        ({"humerus_r": -1.1}, "positive finite"),
        ({"humerus_r": float("nan")}, "positive finite"),
        ({}, "At least one scale factor"),
    ):
        with pytest.raises(ValueError, match=reason):
            _require_scale_factors(bad)  # type: ignore[arg-type]
    _require_scale_factors({"humerus_r": 1.1})


# --- P1: the pinning ceiling itself must be a valid ScalingBounds ----------
# A NaN/inf window makes every ``<``/``>`` in the pin check False, so an
# unvalidated ``expected_bounds`` silently disables the #13991 ceiling and a
# self-consistent widened PASS record verifies (Gemini CR 6432187597).


def _mutate_all(bounds: ScalingBounds, values: tuple[float, float, float]) -> None:
    object.__setattr__(bounds, "scale_factor_min", values[0])
    object.__setattr__(bounds, "scale_factor_max", values[1])
    object.__setattr__(bounds, "rigid_residual_max_m", values[2])


_BOUNDS_FORGERIES: list[tuple[str, Callable[[ScalingBounds], None]]] = [
    ("nan-min", lambda b: object.__setattr__(b, "scale_factor_min", float("nan"))),
    ("nan-max", lambda b: object.__setattr__(b, "scale_factor_max", float("nan"))),
    (
        "nan-residual",
        lambda b: object.__setattr__(b, "rigid_residual_max_m", float("nan")),
    ),
    (
        "infinite-window",
        lambda b: _mutate_all(b, (float("-inf"), float("inf"), float("inf"))),
    ),
    ("inverted", lambda b: _mutate_all(b, (1.15, 0.85, 0.01))),
    (
        "overflow-int",
        lambda b: object.__setattr__(b, "scale_factor_max", OVERFLOWING_INT),
    ),
]
_BOUNDS_IDS = [name for name, _ in _BOUNDS_FORGERIES]


@pytest.mark.parametrize("forge", [fn for _, fn in _BOUNDS_FORGERIES], ids=_BOUNDS_IDS)
def test_verify_rejects_forged_expected_bounds(
    forge: Callable[[ScalingBounds], None],
    nominal: dict[str, float],
    tmp_path,
) -> None:
    forged_bounds = ScalingBounds(
        scale_factor_min=DEFAULT_BOUNDS.scale_factor_min,
        scale_factor_max=DEFAULT_BOUNDS.scale_factor_max,
        rigid_residual_max_m=DEFAULT_BOUNDS.rigid_residual_max_m,
    )
    forge(forged_bounds)
    metrics = _metrics(1.0, nominal)
    with pytest.raises(ValueError, match="expected_bounds"):
        verify_scaling_check_metrics(metrics, expected_bounds=forged_bounds)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="expected_bounds"):
        write_scaling_check(
            metrics,
            out,
            ud_commit=UD_COMMIT,
            expected_bounds=forged_bounds,
        )
    assert not out.exists()


def test_mutated_default_bounds_cannot_disable_the_gate(
    nominal: dict[str, float],
) -> None:
    """The reported bypass: the default argument aliases the module global."""
    originals = (
        DEFAULT_BOUNDS.scale_factor_min,
        DEFAULT_BOUNDS.scale_factor_max,
        DEFAULT_BOUNDS.rigid_residual_max_m,
    )
    widened = _widened(nominal)  # self-consistent PASS for its own wide bounds
    try:
        _mutate_all(DEFAULT_BOUNDS, (float("nan"), float("nan"), float("nan")))
        with pytest.raises(ValueError, match="expected_bounds"):
            verify_scaling_check_metrics(widened)
        _mutate_all(DEFAULT_BOUNDS, (float("-inf"), float("inf"), float("inf")))
        with pytest.raises(ValueError, match="expected_bounds"):
            verify_scaling_check_metrics(widened)
    finally:
        _mutate_all(DEFAULT_BOUNDS, originals)
    assert DEFAULT_BOUNDS.scale_factor_max == originals[1]


def test_run_rejects_forged_bounds_before_recording(
    nominal: dict[str, float],
) -> None:
    forged_bounds = ScalingBounds(
        scale_factor_min=DEFAULT_BOUNDS.scale_factor_min,
        scale_factor_max=DEFAULT_BOUNDS.scale_factor_max,
        rigid_residual_max_m=DEFAULT_BOUNDS.rigid_residual_max_m,
    )
    object.__setattr__(forged_bounds, "rigid_residual_max_m", float("inf"))
    with pytest.raises(ValueError, match="bounds"):
        run_scaling_check(
            _synthetic_capture(),
            capture_sha256=CAPTURE_SHA,
            nominal_lengths_m=nominal,
            bounds=forged_bounds,
        )
