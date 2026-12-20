from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.grf_cop_threshold_contract import (
    GrfCopThresholdContractError,
    ImpulseDriftContractError,
    NumericHygieneContractError,
    NyquistBoundContractError,
    PadlenSpanContractError,
    ZeroPhaseWrenchFilterSpec,
    filter_wrench_and_mask_cop,
)

pytestmark = pytest.mark.unit


def test_zero_phase_lag_chatter_attenuation_and_impulse_conservation() -> None:
    fs_hz = 240.0
    t = np.arange(480, dtype=np.float64) / fs_hz
    fz_clean = 750.0 + 180.0 * np.sin(2.0 * np.pi * 2.5 * t)
    chatter = 65.0 * np.sin(2.0 * np.pi * 75.0 * t)
    fz_raw = fz_clean + chatter

    wrench = np.zeros((t.size, 6), dtype=np.float64)
    wrench[:, 0] = 30.0 * np.sin(2.0 * np.pi * 2.5 * t)
    wrench[:, 2] = fz_raw
    wrench[:, 3] = 0.08 * fz_raw
    wrench[:, 4] = -0.12 * fz_raw

    caller_copy = wrench.copy()

    spec = ZeroPhaseWrenchFilterSpec(
        fs_hz=fs_hz, cutoff_hz=18.0, order=2, fz_min_n=20.0
    )
    res = filter_wrench_and_mask_cop(wrench, spec)

    assert np.array_equal(wrench, caller_copy)
    assert not res.filtered_wrench_6d.flags.writeable
    assert res.padlen == 9

    sl = slice(30, -30)
    a = fz_clean[sl] - np.mean(fz_clean[sl])
    b = res.filtered_wrench_6d[sl, 2] - np.mean(res.filtered_wrench_6d[sl, 2])
    xcorr = np.correlate(a, b, mode="full")
    lag_samples = int(np.argmax(xcorr)) - (a.size - 1)
    assert lag_samples == 0

    residual_rms = float(
        np.sqrt(np.mean((res.filtered_wrench_6d[sl, 2] - fz_clean[sl]) ** 2))
    )
    assert residual_rms < 2.0
    assert np.all(res.valid_contact_mask)
    np.testing.assert_allclose(res.cop_xyz_m[sl, 0], 0.12, atol=1e-3)
    np.testing.assert_allclose(res.cop_xyz_m[sl, 1], 0.08, atol=1e-3)
    np.testing.assert_allclose(res.cop_xyz_m[sl, 2], 0.0, atol=1e-12)
    assert res.linear_impulse_rel_drift <= 5e-3


def test_swing_flight_phase_masks_cop_without_div_zero_or_excursion() -> None:
    fs_hz = 200.0
    n = 240
    wrench = np.zeros((n, 6), dtype=np.float64)
    wrench[:80, 2] = 600.0
    wrench[80:160, 2] = 3.0 * np.sin(np.linspace(0.0, 20.0 * np.pi, 80))
    wrench[160:, 2] = 650.0
    wrench[:, 4] = -45.0

    spec = ZeroPhaseWrenchFilterSpec(
        fs_hz=fs_hz, cutoff_hz=15.0, order=2, fz_min_n=20.0
    )
    with np.errstate(divide="raise", invalid="raise"):
        res = filter_wrench_and_mask_cop(wrench, spec)

    assert np.all(np.isfinite(res.filtered_wrench_6d))
    flight_interior = slice(95, 145)
    assert not np.any(res.valid_contact_mask[flight_interior])
    assert np.all(np.isnan(res.cop_xyz_m[flight_interior]))

    loaded_frames = res.cop_xyz_m[res.valid_contact_mask]
    assert loaded_frames.shape[0] > 100
    assert np.all(np.isfinite(loaded_frames))
    assert float(np.max(np.abs(loaded_frames[:, 0]))) < 0.30

    at_threshold = np.zeros((30, 6), dtype=np.float64)
    at_threshold[:, 2] = 20.0
    res_eq = filter_wrench_and_mask_cop(at_threshold, spec)
    assert not np.any(res_eq.valid_contact_mask)
    assert np.all(np.isnan(res_eq.cop_xyz_m))


@pytest.mark.parametrize(
    ("bad_wrench", "spec_kwargs", "exc_type"),
    [
        (
            np.ones((40, 6)),
            {"fs_hz": 200.0, "cutoff_hz": 100.0},
            NyquistBoundContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": 200.0, "cutoff_hz": 90.0},
            NyquistBoundContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": 200.0, "cutoff_hz": 0.0},
            NyquistBoundContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": -200.0, "cutoff_hz": 15.0},
            NyquistBoundContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": float("nan"), "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": float("inf"), "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": True, "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.ones((40, 6)),
            {"fs_hz": 200.0, "cutoff_hz": 15.0, "order": True},
            NumericHygieneContractError,
        ),
        (
            np.ones((9, 6)),
            {"fs_hz": 200.0, "cutoff_hz": 15.0, "order": 2},
            PadlenSpanContractError,
        ),
        (
            np.ones((40, 6), dtype=np.bool_),
            {"fs_hz": 200.0, "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.full((40, 6), np.nan),
            {"fs_hz": 200.0, "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.full((40, 6), np.inf),
            {"fs_hz": 200.0, "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.ones((40, 5)),
            {"fs_hz": 200.0, "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
        (
            np.ones((40,)),
            {"fs_hz": 200.0, "cutoff_hz": 15.0},
            NumericHygieneContractError,
        ),
    ],
)
def test_dbc_rejects_invalid_inputs_under_python_optimized(
    bad_wrench: np.ndarray,
    spec_kwargs: dict[str, object],
    exc_type: type[GrfCopThresholdContractError],
) -> None:
    with pytest.raises(exc_type):
        spec = ZeroPhaseWrenchFilterSpec(**spec_kwargs)  # type: ignore[arg-type]
        filter_wrench_and_mask_cop(bad_wrench, spec)


def test_forged_spec_is_revalidated_and_impulse_drift_is_recomputed() -> None:
    spec = ZeroPhaseWrenchFilterSpec(fs_hz=200.0, cutoff_hz=15.0)
    object.__setattr__(spec, "cutoff_hz", float("nan"))
    with pytest.raises(NumericHygieneContractError):
        filter_wrench_and_mask_cop(np.ones((40, 6)), spec)
    wrench = np.full((120, 6), 10.0, dtype=np.float64)
    wrench[0, 2] = 5000.0
    tight = ZeroPhaseWrenchFilterSpec(
        fs_hz=200.0, cutoff_hz=15.0, max_impulse_rel_drift=1e-12
    )
    with pytest.raises(ImpulseDriftContractError):
        filter_wrench_and_mask_cop(wrench, tight)
