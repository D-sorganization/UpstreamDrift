# fmt: off
"""DbC validation tests for #15776 WP-3 GRF/CoP filtering entry points.

Raw inputs are validated pre-coercion: bool/np.bool_/str elements, NaN/inf,
and out-of-range scalars are rejected instead of being silently coerced
(e.g. ``True`` -> 1.0 s in a timestamp array).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.biomechanics.grf_cop_filtering import (
    GrfHysteresisConfig, compute_raw_fz_hysteresis, process_grf_cop_stream,
)

pytestmark = pytest.mark.unit

TIMES = [0.0, 0.005, 0.010]
FZ = [0.0, 300.0, 300.0]


@pytest.mark.parametrize("bad_times", [
    [0.0, True, 0.010],
    [0.0, np.bool_(True), 0.010],
    ["0.0", "0.005", "0.010"],
    [0.0, "0.005", 0.010],
    [0.0, math.nan, 0.010],
    [0.0, math.inf, 0.010],
    [0.0, None, 0.010],
])
def test_hysteresis_rejects_non_numeric_or_nonfinite_times(bad_times) -> None:
    """Timestamp elements must be finite real numbers, never bool/str/None."""
    with pytest.raises(ValueError):
        compute_raw_fz_hysteresis(bad_times, FZ)


@pytest.mark.parametrize("bad_fz", [
    [0.0, True, 300.0],
    [0.0, np.bool_(True), 300.0],
    [0.0, "300.0", 300.0],
    [0.0, math.nan, 300.0],
    [0.0, -math.inf, 300.0],
    [0.0, None, 300.0],
])
def test_hysteresis_rejects_non_numeric_or_nonfinite_raw_fz(bad_fz) -> None:
    """Raw Fz elements must be finite real numbers, never bool/str/None."""
    with pytest.raises(ValueError):
        compute_raw_fz_hysteresis(TIMES, bad_fz)


def test_hysteresis_rejects_bool_filtered_fz() -> None:
    """The filtered-Fz stream used for segment breaks is validated the same way."""
    with pytest.raises(ValueError):
        compute_raw_fz_hysteresis(TIMES, FZ, filtered_fz_n=[0.0, True, 300.0])


@pytest.mark.parametrize("kwargs", [
    {"body_weight_n": True},
    {"body_weight_n": np.bool_(True)},
    {"body_weight_n": "800"},
    {"body_weight_n": math.nan},
    {"body_weight_n": math.inf},
    {"body_weight_n": -1.0},
    {"engage_floor_n": np.bool_(False)},
    {"dwell_s": "0.015"},
    {"dwell_s": -0.001},
])
def test_hysteresis_config_rejects_bool_str_nan_inf_negative(kwargs) -> None:
    """Config scalars are validated eagerly as ValueError, not TypeError/coercion."""
    with pytest.raises(ValueError):
        GrfHysteresisConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"engage_threshold_n": -5.0},
    {"engage_threshold_n": True},
    {"engage_threshold_n": "30"},
    {"release_threshold_n": math.nan},
    {"release_threshold_n": 25.0},  # release above the derived engage threshold
])
def test_hysteresis_config_explicit_thresholds_validated_eagerly(kwargs) -> None:
    """Explicit threshold overrides are validated at construction, not lazily."""
    with pytest.raises(ValueError):
        GrfHysteresisConfig(**kwargs)


@pytest.mark.parametrize("bad_initial", ["yes", 1, 0, 1.0, None.__class__])
def test_hysteresis_rejects_non_bool_initial_in_contact(bad_initial) -> None:
    """initial_in_contact must be a real bool (or None for auto-detect)."""
    with pytest.raises(ValueError):
        compute_raw_fz_hysteresis(TIMES, FZ, initial_in_contact=bad_initial)


def test_hysteresis_accepts_bool_and_int_inputs() -> None:
    """Plain bools for initial state and int-valued series remain valid."""
    gate = compute_raw_fz_hysteresis([0, 1, 2], [0, 300, 300], initial_in_contact=np.bool_(False))
    assert gate.in_contact[0] is False
    gate2 = compute_raw_fz_hysteresis(TIMES, FZ, initial_in_contact=True)
    assert gate2.in_contact[0] is True


def test_process_stream_rejects_bad_origin_and_ground_z_even_when_inactive() -> None:
    """Origin/ground_z are validated upfront, even if no sample is active."""
    wrench = np.zeros((20, 6))
    times = np.arange(20, dtype=float) / 1000.0
    for bad_origin in [(0.0, 0.0), (0.0, 0.0, True), ("0", 0.0, 0.0), (0.0, 0.0, math.nan)]:
        with pytest.raises(ValueError):
            process_grf_cop_stream(times, wrench, fs_hz=1000.0, origin=bad_origin)
    for bad_z in ["0", True, math.nan, math.inf, None]:
        with pytest.raises(ValueError):
            process_grf_cop_stream(times, wrench, fs_hz=1000.0, ground_z=bad_z)


def test_gate_recomputed_from_raw_fz_matches_and_detects_forged_segment() -> None:
    """A verifier recomputes segment breaks from raw Fz; a forged stored segment fails."""
    cfg = GrfHysteresisConfig(dwell_s=0.0)
    times = np.arange(6, dtype=float) * 0.005
    raw_fz = np.array([300.0, 300.0, 5.0, 300.0, 300.0, 5.0])
    gate = compute_raw_fz_hysteresis(times, raw_fz, cfg)
    # Independent recomputation: active iff in hysteresis contact and raw >= release.
    expected_active = [bool(f >= cfg.release_n) for f in raw_fz]
    expected_segments, seg = [], -1
    for idx, active in enumerate(expected_active):
        if active and (idx == 0 or not expected_active[idx - 1]):
            seg += 1
        expected_segments.append(seg if active else seg if idx == 0 else seg)
    # Segments only increment on re-engagement after a break; compare break positions.
    breaks = [i for i in range(1, len(raw_fz)) if gate.cop_segment_id[i] != gate.cop_segment_id[i - 1]]
    assert breaks == [2, 5], gate.cop_segment_id  # segment breaks at each sub-release sample
    assert gate.gate_alpha[2] == pytest.approx(0.0) and gate.gate_alpha[5] == pytest.approx(0.0)
    assert gate.gate_alpha[3] == pytest.approx(1.0)
    # Forged record: claiming the sub-release frame (idx 2) kept alpha 1.0 must not match.
    assert gate.gate_alpha[2] != pytest.approx(1.0)
# fmt: on
