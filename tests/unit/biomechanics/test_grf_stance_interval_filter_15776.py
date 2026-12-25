"""#15776 WP-3: the zero-phase wrench filter runs within each stance interval.

The binding contract says the dual-pass Butterworth is applied "with padding within
each stance interval". Filtering the whole series instead smears stance load into
flight frames (pre-ringing before heel strike) and pulls the stance edges toward the
zero flight load. These tests pin the per-interval behaviour.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics.cop_grf_replay_harness import (
    ContactPointRecord,
    signed_distance_to_polygon_2d,
)
from src.shared.python.biomechanics.grf_cop_filtering import (
    FilteredGrfCopStream,
    RawWrenchCopStream,
    compute_raw_fz_hysteresis,
    filter_wrench_per_stance,
    process_grf_cop_stream,
    stance_intervals,
    zero_phase_filter_wrench_6d,
)
from src.shared.python.biomechanics.grf_cop_physics import GrfCopContractError
from src.shared.python.biomechanics.simulation_output import (
    OutputMeta,
    SimulationOutput,
)

pytestmark = pytest.mark.unit

FS_HZ = 200.0
FLIGHT_N = 40
STANCE_N = 160
STANCE_FZ_N = 800.0
NOISE_HZ = 65.0
NOISE_N = 30.0
CUTOFF_HZ = 18.0  # the WP-3 contract's effective cutoff
# Relative tolerance for "a constant stance load passes the filter unchanged".
CONSTANT_RTOL = 1e-9


def _series(
    stance_n: int = STANCE_N, *, noisy: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """flight -> stance -> flight, with optional high-frequency noise during stance."""
    n = FLIGHT_N + stance_n + FLIGHT_N
    t = np.arange(n, dtype=float) / FS_HZ
    w = np.zeros((n, 6))
    stance = slice(FLIGHT_N, FLIGHT_N + stance_n)
    w[stance, 2] = STANCE_FZ_N
    if noisy:
        w[stance, 2] += NOISE_N * np.sin(2.0 * math.pi * NOISE_HZ * t[stance])
    w[stance, 0] = STANCE_FZ_N / 20.0
    w[stance, 4] = STANCE_FZ_N / 10.0
    return t, w


def _contact_mask(n: int, *runs: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for start, stop in runs:
        mask[start:stop] = True
    return mask


def _frames(t: np.ndarray, w: np.ndarray) -> list[list[ContactPointRecord]]:
    return [
        [
            ContactPointRecord(
                f"c_{i}",
                "calcn_l",
                "left",
                (0.1, 0.0, 0.0),
                (float(w[i, 0]), float(w[i, 1]), float(w[i, 2])),
            )
        ]
        for i in range(t.size)
    ]


def test_stance_intervals_are_half_open_runs() -> None:
    mask = [False, True, True, False, True, False, False, True]
    assert stance_intervals(mask) == ((1, 3), (4, 5), (7, 8))
    assert stance_intervals([False, False]) == ()
    assert stance_intervals([True, True]) == ((0, 2),)


def test_flight_frames_keep_the_raw_wrench() -> None:
    t, w = _series()
    mask = _contact_mask(t.size, (FLIGHT_N, FLIGHT_N + STANCE_N))
    filtered, prov = filter_wrench_per_stance(t, w, mask, effective_cutoff_hz=CUTOFF_HZ)
    np.testing.assert_array_equal(filtered[~mask], w[~mask])
    assert prov.applied is True
    whole, _ = zero_phase_filter_wrench_6d(t, w, effective_cutoff_hz=CUTOFF_HZ)
    assert np.any(whole[~mask] != w[~mask])  # the old whole-series filter leaks


def test_constant_stance_load_is_not_pulled_toward_flight_zero() -> None:
    t, w = _series(noisy=False)
    mask = _contact_mask(t.size, (FLIGHT_N, FLIGHT_N + STANCE_N))
    filtered, _ = filter_wrench_per_stance(t, w, mask, effective_cutoff_hz=CUTOFF_HZ)
    np.testing.assert_allclose(filtered[mask], w[mask], rtol=CONSTANT_RTOL)
    whole, _ = zero_phase_filter_wrench_6d(t, w, effective_cutoff_hz=CUTOFF_HZ)
    assert not np.allclose(whole[mask], w[mask], rtol=CONSTANT_RTOL)


def test_stance_noise_is_still_attenuated() -> None:
    t, w = _series()
    mask = _contact_mask(t.size, (FLIGHT_N, FLIGHT_N + STANCE_N))
    filtered, prov = filter_wrench_per_stance(t, w, mask, effective_cutoff_hz=CUTOFF_HZ)
    core = slice(FLIGHT_N + STANCE_N // 4, FLIGHT_N + 3 * STANCE_N // 4)
    raw_dev = np.std(w[core, 2] - STANCE_FZ_N)
    filt_dev = np.std(filtered[core, 2] - STANCE_FZ_N)
    assert filt_dev < raw_dev / 10.0
    assert prov.mode.endswith("per_stance")
    assert prov.sample_rate_hz == pytest.approx(FS_HZ)


def test_short_stance_interval_falls_back_raw_with_provenance() -> None:
    t, w = _series()
    _, base = zero_phase_filter_wrench_6d(t, w, effective_cutoff_hz=CUTOFF_HZ)
    short = base.min_required_samples - 1
    start = FLIGHT_N + STANCE_N + FLIGHT_N // 4
    mask = _contact_mask(
        t.size, (FLIGHT_N, FLIGHT_N + STANCE_N), (start, start + short)
    )
    w[start : start + short, 2] = STANCE_FZ_N
    filtered, prov = filter_wrench_per_stance(t, w, mask, effective_cutoff_hz=CUTOFF_HZ)
    np.testing.assert_array_equal(
        filtered[start : start + short], w[start : start + short]
    )
    assert prov.applied is True
    assert "short_span" in prov.fallback_reason
    assert "1/2" in prov.fallback_reason


def test_no_stance_is_an_explicit_raw_fallback() -> None:
    t, w = _series()
    filtered, prov = filter_wrench_per_stance(
        t, w, np.zeros(t.size, dtype=bool), effective_cutoff_hz=CUTOFF_HZ
    )
    np.testing.assert_array_equal(filtered, w)
    assert prov.applied is False
    assert prov.label == "raw_fallback"
    assert "no_stance" in prov.fallback_reason


def test_contact_stream_filters_within_stance() -> None:
    t, w = _series()
    stream = process_grf_cop_stream(t, _frames(t, w))
    assert isinstance(stream, FilteredGrfCopStream)
    flight = ~np.asarray(stream.in_contact)
    assert flight.any()
    filtered = np.array([[*f, *m] for f, m in stream.filtered_wrench_o])
    raw = np.array([[*f, *m] for f, m in stream.raw_wrench_o])
    np.testing.assert_array_equal(filtered[flight], raw[flight])
    assert stream.filter_provenance.mode.endswith("per_stance")


def test_raw_wrench_stream_filters_within_stance() -> None:
    t, w = _series()
    stream = process_grf_cop_stream(w, fs_hz=FS_HZ)
    assert isinstance(stream, RawWrenchCopStream)
    stance = compute_raw_fz_hysteresis(t, w[:, 2], stream.config).in_contact
    expected, _ = filter_wrench_per_stance(
        t, w, stance, effective_cutoff_hz=CUTOFF_HZ, fs_hz=FS_HZ
    )
    np.testing.assert_array_equal(stream.filtered_wrench_6d, expected)
    np.testing.assert_array_equal(stream.filtered_wrench_6d[:FLIGHT_N], w[:FLIGHT_N])
    assert stream.filter_provenance.mode.endswith("per_stance")


def test_single_sample_raw_stream_keeps_the_given_sample_rate() -> None:
    stream = process_grf_cop_stream(np.full((1, 6), STANCE_FZ_N), fs_hz=FS_HZ)
    assert stream.filter_provenance.sample_rate_hz == pytest.approx(FS_HZ)
    assert stream.filter_provenance.applied is False


@pytest.mark.parametrize(
    "mask",
    [
        np.ones(3, dtype=bool),
        [1, 0, 1],
        ["yes"] * (2 * FLIGHT_N + STANCE_N),
        np.ones((2 * FLIGHT_N + STANCE_N, 1), dtype=bool),
        None,
    ],
)
def test_contact_mask_contract(mask: Any) -> None:
    t, w = _series()
    with pytest.raises(GrfCopContractError):
        filter_wrench_per_stance(t, w, mask, effective_cutoff_hz=CUTOFF_HZ)


def test_wrench_shape_contract() -> None:
    t, w = _series()
    mask = np.ones(t.size, dtype=bool)
    with pytest.raises(GrfCopContractError):
        filter_wrench_per_stance(t, w[:, :5], mask, effective_cutoff_hz=CUTOFF_HZ)
    with pytest.raises(GrfCopContractError):
        stance_intervals(np.ones((2, 2), dtype=bool))


def test_liftoff_moment_smear_does_not_report_a_false_bos_excursion() -> None:
    """FC-022 (#17395): an unloaded foot must not smear its moment into a false excursion.

    The left foot keeps a residual contact torque while its normal load decays through
    the release threshold. Filtering each foot over its own active stance prevents the
    unloaded foot's prior load from smearing into the single-support frames, so both
    the published filtered CoP and the BoS flag stay inside the right foot's hull.
    """
    hulls = {
        "left": [(-0.05, -0.08), (0.05, -0.08), (0.05, 0.08), (-0.05, 0.08)],
        "right": [(0.08, -0.08), (0.22, -0.08), (0.22, 0.08), (0.08, 0.08)],
    }
    fs = 1000.0
    n_stance, n_decay, n_tail = 300, 40, 100
    left = np.concatenate(
        [
            np.full(n_stance, 300.0),
            np.linspace(300.0, 0.0, n_decay, endpoint=False),
            np.zeros(n_tail),
        ]
    )
    right = np.concatenate([np.full(n_stance + n_decay, 300.0), np.zeros(n_tail)])
    t = np.arange(left.size) / fs
    frames = [
        [
            ContactPointRecord(
                "l",
                "foot_l",
                "left",
                (0.0, 0.0, 0.0),
                (0.0, 0.0, float(lf)),
                (0.0, 12.0, 0.0),
            ),
            ContactPointRecord(
                "r", "foot_r", "right", (0.15, 0.0, 0.0), (0.0, 0.0, float(rf))
            ),
        ]
        for lf, rf in zip(left, right, strict=True)
    ]
    stream = process_grf_cop_stream(t, frames, foot_hulls=hulls, cutoff_hz=CUTOFF_HZ)
    assert isinstance(stream, FilteredGrfCopStream)
    margins = np.asarray(stream.bos_margin_m)
    worst = int(np.argmin(margins))
    assert margins.min() >= 0.0, (
        f"false BoS excursion {margins[worst]:.4f} m at frame {worst} "
        f"(filtered CoP {stream.filtered_cop_m[worst]}, state {stream.contact_state[worst]})"
    )
    for idx, state in enumerate(stream.contact_state):
        f_cop = stream.filtered_cop_m[idx]
        if state == "right_only" and f_cop is not None:
            assert signed_distance_to_polygon_2d(f_cop[:2], hulls["right"]) >= 0.0


def test_bilateral_liftoff_publishes_unsmearing_filtered_wrench_cop_and_canonical_bos() -> (
    None
):
    """FC-022 (#17395): published filtered wrench/CoP and canonical SimulationOutput must not carry the -0.0603 m liftoff smear."""
    hulls = {
        "left": [(-0.25, -0.05), (-0.15, -0.05), (-0.15, 0.05), (-0.25, 0.05)],
        "right": [(0.15, -0.05), (0.25, -0.05), (0.25, 0.05), (0.15, 0.05)],
    }
    n_double, n_single = 80, 80
    n_total = n_double + n_single
    t = np.arange(n_total, dtype=float) / FS_HZ
    frames = [
        [
            ContactPointRecord(
                "l",
                "foot_l",
                "left",
                (-0.2, 0.0, 0.0),
                (0.0, 0.0, 400.0 if i < n_double else 0.0),
            ),
            ContactPointRecord(
                "r", "foot_r", "right", (0.2, 0.0, 0.0), (0.0, 0.0, 400.0)
            ),
        ]
        for i in range(n_total)
    ]
    stream = process_grf_cop_stream(t, frames, foot_hulls=hulls, cutoff_hz=CUTOFF_HZ)
    assert isinstance(stream, FilteredGrfCopStream)

    first_liftoff = n_double
    assert stream.contact_state[first_liftoff] == "right_only"
    ff, fm = stream.filtered_wrench_o[first_liftoff]
    assert ff[2] == pytest.approx(400.0, abs=1e-6)
    f_cop = stream.filtered_cop_m[first_liftoff]
    assert f_cop is not None
    assert f_cop[0] == pytest.approx(0.2, abs=1e-6)
    assert signed_distance_to_polygon_2d(f_cop[:2], hulls["right"]) == pytest.approx(
        0.05, abs=1e-6
    )
    assert stream.bos_valid[first_liftoff] is True
    assert stream.bos_margin_m[first_liftoff] == pytest.approx(0.05, abs=1e-6)

    canonical = SimulationOutput.build(
        time_s=float(t[first_liftoff]),
        filtered_wrench_6d=(*ff, *fm),
        foot_hull=hulls["right"],
        meta=OutputMeta(
            contact_state=stream.contact_state[first_liftoff],
            gate_alpha=stream.gate_alpha[first_liftoff],
        ),
    )
    assert canonical.bos_valid is True
    assert canonical.bos_margin_m == pytest.approx(0.05, abs=1e-6)


def test_bos_uses_denoised_filtered_cop_and_rejects_high_frequency_stance_noise() -> (
    None
):
    """FC-022 (#17395): BoS must evaluate the denoised filtered CoP so stance noise does not cause false excursions."""
    hull = [(0.0, -0.05), (0.20, -0.05), (0.20, 0.05), (0.0, 0.05)]
    fs = 1000.0
    n_frames = 600
    t = np.arange(n_frames, dtype=float) / fs
    fz = 600.0
    true_x = 0.010  # 10 mm inside left edge at x = 0.0
    false_invalid = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        noisy_x = true_x + rng.normal(0.0, 0.005, size=n_frames)
        frames = [
            [
                ContactPointRecord(
                    f"l_{i}",
                    "foot_l",
                    "left",
                    (0.10, 0.0, 0.0),
                    (0.0, 0.0, fz),
                    (0.0, (0.10 - float(noisy_x[i])) * fz, 0.0),
                )
            ]
            for i in range(n_frames)
        ]
        stream = process_grf_cop_stream(
            t, frames, foot_hulls={"left": hull}, cutoff_hz=CUTOFF_HZ
        )
        assert isinstance(stream, FilteredGrfCopStream)
        false_invalid += sum(not ok for ok in stream.bos_valid)
        for idx, f_cop in enumerate(stream.filtered_cop_m):
            assert f_cop is not None
            assert stream.bos_margin_m[idx] == pytest.approx(
                signed_distance_to_polygon_2d(f_cop[:2], hull), abs=1e-12
            )
    assert false_invalid == 0
