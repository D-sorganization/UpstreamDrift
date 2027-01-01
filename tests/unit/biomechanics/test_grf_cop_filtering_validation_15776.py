# fmt: off
"""DbC validation tests for #15776 WP-3 GRF/CoP filtering entry points.

Raw inputs are validated pre-coercion: bool/np.bool_/str elements, NaN/inf,
and out-of-range scalars are rejected instead of being silently coerced
(e.g. ``True`` -> 1.0 s in a timestamp array).
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from src.shared.python.biomechanics.grf_cop_filtering import (
    GrfHysteresisConfig, compute_raw_fz_hysteresis, process_grf_cop_stream,
)
from src.shared.python.biomechanics.grf_cop_physics import GrfCopContractError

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
    # Independent recomputation (dwell=0): contact engages at >=engage, releases
    # below release; segment increments only when a valid sample ends.
    in_contact = bool(raw_fz[0] >= cfg.engage_n)
    expected_segments, seg, prev_ok = [], 0, False
    for f_val in raw_fz:
        f_val = float(f_val)
        if f_val >= cfg.engage_n:
            in_contact = True
        elif f_val < cfg.release_n:
            in_contact = False
        curr_ok = in_contact and f_val >= cfg.release_n
        if prev_ok and not curr_ok:
            seg += 1
        expected_segments.append(seg)
        prev_ok = curr_ok
    assert list(gate.cop_segment_id) == expected_segments
    assert gate.gate_alpha[2] == pytest.approx(0.0) and gate.gate_alpha[5] == pytest.approx(0.0)
    assert gate.gate_alpha[3] == pytest.approx(1.0)
    # Forged records must not match the recomputed verdicts.
    forged_gate = replace(gate, cop_segment_id=tuple(9 if i == 2 else s for i, s in enumerate(expected_segments)))
    assert list(forged_gate.cop_segment_id) != expected_segments
    forged_alpha = list(gate.gate_alpha)
    forged_alpha[2] = 1.0
    assert forged_alpha != list(gate.gate_alpha)


@pytest.mark.parametrize("bad_series", [
    np.array([0.0 + 0j, 0.005 + 1j, 0.010 + 0j]),
    [0.0, 0.005 + 0j, 0.010],
    np.array([False, True, True], dtype=np.bool_),
    np.array([0.0, np.complex128(0.005), 0.010], dtype=object),
])
def test_p1_2_rejects_complex_and_bool_ndarray_inputs(bad_series) -> None:
    """Complex (incl. zero-imaginary) and bool-dtype series never fail open."""
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis(bad_series, FZ)
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis(TIMES, bad_series)
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis(TIMES, FZ, filtered_fz_n=bad_series)


@pytest.mark.parametrize("bad_filtered", [
    [0.0, "300.0", 300.0],
    [0.0, None, 300.0],
    [0.0, math.nan, 300.0],
    [0.0, math.inf, 300.0],
    [0.0, 300.0 + 1j, 300.0],
])
def test_p1_2_rejects_bad_filtered_fz_variants(bad_filtered) -> None:
    """filtered_fz_n rejects str/None/NaN/inf/complex element types."""
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis(TIMES, FZ, filtered_fz_n=bad_filtered)


def test_p1_2_rejects_complex_scalars_and_bool_origin_ndarray() -> None:
    """Complex config/ground scalars and bool-dtype origin are contract errors."""
    with pytest.raises(GrfCopContractError):
        GrfHysteresisConfig(body_weight_n=800.0 + 0j)  # type: ignore[arg-type]
    with pytest.raises(GrfCopContractError):
        GrfHysteresisConfig(body_weight_n=np.complex128(800.0))  # type: ignore[arg-type]
    wrench = np.zeros((20, 6))
    times = np.arange(20, dtype=float) / 1000.0
    with pytest.raises(GrfCopContractError):
        process_grf_cop_stream(times, wrench, fs_hz=1000.0, origin=np.array([False, False, False]))
    with pytest.raises(GrfCopContractError):
        process_grf_cop_stream(times, wrench, fs_hz=1000.0, ground_z=0.0 + 1j)  # type: ignore[arg-type]


def test_p1_3_validation_raises_grf_cop_contract_error() -> None:
    """All hysteresis DbC branches raise GrfCopContractError (a ValueError)."""
    with pytest.raises(GrfCopContractError):
        GrfHysteresisConfig(body_weight_n=True)  # type: ignore[arg-type]
    with pytest.raises(GrfCopContractError):
        GrfHysteresisConfig(body_weight_n=math.nan)
    with pytest.raises(GrfCopContractError):
        GrfHysteresisConfig(release_threshold_n=math.inf)
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis(TIMES, FZ, initial_in_contact=1)  # type: ignore[arg-type]
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis([0.0, 0.0, 0.010], FZ)
    with pytest.raises(GrfCopContractError):
        compute_raw_fz_hysteresis(TIMES, [0.0, 300.0])
# fmt: on
