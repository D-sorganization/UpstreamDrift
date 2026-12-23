"""Impact-weighted shaft-bend fit (#15443 F9).

The F3 delivery audit traced about 0.9 deg of lost spin loft to fit error near
contact, where the head turns fastest relative to the shaft. Frame weights that
rise near the contact frame let the head markers there win against the
smoothness term. A sharp lead kick at contact is the synthetic case.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.contracts import (
    ContractLevel,
    get_contract_level,
    set_contract_level,
)
from src.shared.python.motion_matching.club_models import DRIVER
from src.shared.python.motion_matching.club_shaft_chain import build_shaft_chain
from src.shared.python.motion_matching.shaft_bend_fit import (
    BendFit,
    ChainGeometry,
    ImpactWeighting,
    fit_shaft_bend,
    impact_frame_weights,
    load_bend_settings,
    load_impact_weighting,
    marker_positions,
    observability,
    shape_basis,
)

pytestmark = pytest.mark.unit

SAMPLE_RATE_HZ = 360.0
FRAMES = 60
CONTACT = 40
KICK_DEG = 4.0  # lead kick added at contact, club x plane
KICK_SIGMA_FRAMES = 1.0
#: Head and shaft markers in the club-body frame (as test_shaft_bend_fit).
OFFSETS = np.array(
    [
        [0.020, 0.040, 0.085],
        [-0.025, 0.110, 0.125],
        [0.025, 0.120, 0.135],
        [0.0, -0.667, 0.064],
        [0.025, -0.740, 0.087],
        [0.0, -0.788, 0.064],
    ]
)


@pytest.fixture(scope="module")
def geometry() -> ChainGeometry:
    return ChainGeometry.from_chain(build_shaft_chain(DRIVER))


@pytest.fixture(params=["default", "off"])
def contract_level(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run each contract test with contracts on and off (as under ``-O``)."""
    prior = get_contract_level()
    if request.param == "off":
        set_contract_level(ContractLevel.OFF)
    try:
        yield
    finally:
        set_contract_level(prior)


def _kicked_markers(geometry: ChainGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Markers and truth for a smooth load plus a sharp lead kick at contact."""
    frames = np.arange(FRAMES)
    pulse = np.sin(np.linspace(0.0, math.pi, FRAMES)) ** 2
    kick = np.exp(-0.5 * ((frames - CONTACT) / KICK_SIGMA_FRAMES) ** 2)
    slope = np.radians(10.0) * pulse + np.radians(KICK_DEG) * kick
    truth = np.zeros((FRAMES, geometry.n_joints, 2))
    truth[..., 0] = slope[:, None] * shape_basis(geometry, 1)[0][None, :]
    markers = np.stack([marker_positions(geometry, b, OFFSETS) for b in truth])
    return markers, truth


def test_settings_file_carries_a_sourced_weighting() -> None:
    weighting = load_impact_weighting()
    assert weighting.peak_gain > 1.0
    assert weighting.half_width_s > 0.0


def test_profile_peaks_at_contact_and_decays_to_one() -> None:
    weighting = load_impact_weighting()
    weights = impact_frame_weights(FRAMES, CONTACT, SAMPLE_RATE_HZ, weighting)
    assert weights.shape == (FRAMES,)
    assert int(np.argmax(weights)) == CONTACT
    assert weights[CONTACT] == pytest.approx(weighting.peak_gain)
    assert weights[0] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(weights[: CONTACT + 1]) >= 0.0)
    assert np.all(np.diff(weights[CONTACT:]) <= 0.0)


def test_weight_is_halfway_back_at_the_half_width() -> None:
    weighting = load_impact_weighting()
    steps = 4  # a sample rate that puts a frame exactly at the half width
    weights = impact_frame_weights(
        FRAMES, CONTACT, steps / weighting.half_width_s, weighting
    )
    half = 1.0 + 0.5 * (weighting.peak_gain - 1.0)
    assert weights[CONTACT + steps] == pytest.approx(half, rel=1e-12)
    assert weights[CONTACT - steps] == pytest.approx(half, rel=1e-12)


def test_unit_gain_gives_uniform_weights() -> None:
    flat = ImpactWeighting(peak_gain=1.0, half_width_s=0.01)
    weights = impact_frame_weights(FRAMES, CONTACT, SAMPLE_RATE_HZ, flat)
    np.testing.assert_array_equal(weights, np.ones(FRAMES))


def test_weighting_recovers_the_contact_kick(geometry: ChainGeometry) -> None:
    markers, truth = _kicked_markers(geometry)
    settings = load_bend_settings()
    plain = fit_shaft_bend(geometry, markers, OFFSETS, settings)
    weights = impact_frame_weights(
        FRAMES, CONTACT, SAMPLE_RATE_HZ, load_impact_weighting()
    )
    weighted = fit_shaft_bend(geometry, markers, OFFSETS, settings, (), weights)
    true_slope = np.degrees(truth[CONTACT, :, 0].sum())
    plain_error = abs(np.degrees(plain.bend[CONTACT, :, 0].sum()) - true_slope)
    weighted_error = abs(np.degrees(weighted.bend[CONTACT, :, 0].sum()) - true_slope)
    assert weighted_error < plain_error
    assert weighted.rms_m[CONTACT] < plain.rms_m[CONTACT]


def test_unit_frame_weights_match_the_unweighted_fit(geometry: ChainGeometry) -> None:
    markers, _ = _kicked_markers(geometry)
    settings = load_bend_settings()
    plain = fit_shaft_bend(geometry, markers, OFFSETS, settings)
    ones = fit_shaft_bend(geometry, markers, OFFSETS, settings, (), np.ones(FRAMES))
    np.testing.assert_allclose(ones.bend, plain.bend, atol=1e-12)


BAD_WEIGHTINGS: list[dict[str, Any]] = [
    {"peak_gain": 0.5},
    {"peak_gain": math.nan},
    {"peak_gain": math.inf},
    {"peak_gain": True},
    {"peak_gain": "2"},
    {"half_width_s": 0.0},
    {"half_width_s": -0.01},
    {"half_width_s": math.nan},
    {"half_width_s": False},
]


@pytest.mark.parametrize("change", BAD_WEIGHTINGS)
def test_weighting_rejects_bad_settings(
    change: dict[str, Any], contract_level: None
) -> None:
    base = load_impact_weighting()
    with pytest.raises((ValueError, TypeError)):
        dataclasses.replace(base, **change)


BAD_PROFILE_ARGS: list[tuple[Any, Any, Any]] = [
    (0, 0, SAMPLE_RATE_HZ),
    (True, 0, SAMPLE_RATE_HZ),
    (FRAMES, FRAMES, SAMPLE_RATE_HZ),
    (FRAMES, -1, SAMPLE_RATE_HZ),
    (FRAMES, 1.5, SAMPLE_RATE_HZ),
    (FRAMES, CONTACT, 0.0),
    (FRAMES, CONTACT, math.inf),
    (FRAMES, CONTACT, math.nan),
    (FRAMES, CONTACT, True),
]


@pytest.mark.parametrize(("frames", "contact", "rate"), BAD_PROFILE_ARGS)
def test_profile_rejects_bad_arguments(
    frames: Any, contact: Any, rate: Any, contract_level: None
) -> None:
    with pytest.raises((ValueError, TypeError)):
        impact_frame_weights(frames, contact, rate, load_impact_weighting())


BAD_FRAME_WEIGHTS: list[np.ndarray] = [
    np.ones(FRAMES - 1),
    np.ones((FRAMES, 1)),
    np.full(FRAMES, -1.0),
    np.full(FRAMES, np.nan),
    np.full(FRAMES, np.inf),
]


@pytest.mark.parametrize("frame_weights", BAD_FRAME_WEIGHTS)
def test_fit_rejects_bad_frame_weights(
    geometry: ChainGeometry, frame_weights: np.ndarray, contract_level: None
) -> None:
    markers, _ = _kicked_markers(geometry)
    with pytest.raises(ValueError, match="frame_weights"):
        fit_shaft_bend(
            geometry, markers, OFFSETS, load_bend_settings(), (), frame_weights
        )


BOOL_FRAME_WEIGHTS: list[Any] = [
    np.ones(FRAMES, dtype=bool),
    [True] * FRAMES,
    np.array([True] + [1.0] * (FRAMES - 1), dtype=object),
]


@pytest.mark.parametrize("frame_weights", BOOL_FRAME_WEIGHTS)
def test_fit_rejects_boolean_frame_weights(
    geometry: ChainGeometry, frame_weights: Any, contract_level: None
) -> None:
    markers, _ = _kicked_markers(geometry)
    with pytest.raises(TypeError, match="frame_weights"):
        fit_shaft_bend(
            geometry, markers, OFFSETS, load_bend_settings(), (), frame_weights
        )


NON_REAL_FRAME_WEIGHTS: list[Any] = [
    np.ones(FRAMES, dtype=complex),
    [1 + 2j] + [1.0] * (FRAMES - 1),
    [True] + [1.0] * (FRAMES - 1),
    np.array(["1.0"] * FRAMES),
    ["1.0"] * FRAMES,
]


@pytest.mark.parametrize("frame_weights", NON_REAL_FRAME_WEIGHTS)
def test_fit_rejects_non_real_frame_weights(
    geometry: ChainGeometry, frame_weights: Any, contract_level: None
) -> None:
    markers, _ = _kicked_markers(geometry)
    with pytest.raises(TypeError, match="frame_weights"):
        fit_shaft_bend(
            geometry, markers, OFFSETS, load_bend_settings(), (), frame_weights
        )


def test_fit_rejects_object_frame_weights_of_huge_ints(
    geometry: ChainGeometry, contract_level: None
) -> None:
    markers, _ = _kicked_markers(geometry)
    frame_weights = np.array([10**400] * FRAMES, dtype=object)
    with pytest.raises(ValueError, match="finite"):
        fit_shaft_bend(
            geometry, markers, OFFSETS, load_bend_settings(), (), frame_weights
        )


def test_fit_accepts_object_frame_weights_of_numpy_floats(
    geometry: ChainGeometry, contract_level: None
) -> None:
    markers, _ = _kicked_markers(geometry)
    frame_weights = np.array([np.float32(1.0)] * FRAMES, dtype=object)
    fitted = fit_shaft_bend(
        geometry, markers, OFFSETS, load_bend_settings(), (), frame_weights
    )
    unweighted = fit_shaft_bend(geometry, markers, OFFSETS, load_bend_settings(), ())
    assert fitted.bend == pytest.approx(unweighted.bend)


def test_profile_accepts_numpy_scalars(contract_level: None) -> None:
    weighting = load_impact_weighting()
    weights = impact_frame_weights(
        np.int64(FRAMES), np.int64(CONTACT), np.float32(SAMPLE_RATE_HZ), weighting
    )
    assert weights.shape == (FRAMES,)
    assert weights[CONTACT] == pytest.approx(weighting.peak_gain)


@pytest.mark.parametrize("field", ["peak_gain", "half_width_s"])
def test_weighting_rejects_huge_int_with_contract_error(
    field: str, contract_level: None
) -> None:
    with pytest.raises(ValueError, match="finite"):
        dataclasses.replace(load_impact_weighting(), **{field: 10**400})


def test_profile_rejects_huge_int_rate_with_contract_error(
    contract_level: None,
) -> None:
    with pytest.raises(ValueError, match="finite"):
        impact_frame_weights(FRAMES, CONTACT, 10**400, load_impact_weighting())


def test_load_impact_weighting_accepts_str_path(contract_level: None) -> None:
    from src.shared.python.motion_matching.shaft_bend_fit import SETTINGS_PATH

    assert load_impact_weighting(str(SETTINGS_PATH)) == load_impact_weighting()
    assert load_bend_settings(str(SETTINGS_PATH)) == load_bend_settings()


@pytest.mark.parametrize("path", [3, b"x", ["a"]])
def test_load_impact_weighting_rejects_non_path(
    path: Any, contract_level: None
) -> None:
    with pytest.raises(TypeError, match="path"):
        load_impact_weighting(path)


def test_contact_gain_is_the_residual_multiplier_not_the_cost_weight() -> None:
    """``peak_gain`` multiplies the residual, so the cost weight is its square."""
    gain = load_impact_weighting().peak_gain
    weights = impact_frame_weights(
        FRAMES, CONTACT, SAMPLE_RATE_HZ, load_impact_weighting()
    )
    assert weights[CONTACT] == pytest.approx(gain)
    # least_squares minimises 1/2 ||r||^2, so contact carries gain**2 of evidence.
    assert weights[CONTACT] ** 2 == pytest.approx(gain * gain)


ZERO_FRAME_WEIGHTS: list[Any] = [
    np.zeros(FRAMES),
    np.full(FRAMES, -0.0),
    [0.0] * FRAMES,
]


@pytest.mark.parametrize("frame_weights", ZERO_FRAME_WEIGHTS)
def test_fit_rejects_all_zero_frame_weights(
    geometry: ChainGeometry, frame_weights: Any, contract_level: None
) -> None:
    """Zeroing every weight drops every marker row and the bend is not identified."""
    markers, _ = _kicked_markers(geometry)
    with pytest.raises(ValueError, match="frame_weights"):
        fit_shaft_bend(
            geometry, markers, OFFSETS, load_bend_settings(), (), frame_weights
        )


def test_fit_rejects_weights_positive_only_on_a_frameless_marker_frame(
    geometry: ChainGeometry, contract_level: None
) -> None:
    """A weight that lands only on a frame without markers still drops every row."""
    markers, _ = _kicked_markers(geometry)
    markers[0] = np.nan
    weights = np.zeros(FRAMES)
    weights[0] = 1.0
    with pytest.raises(ValueError, match="marked frame"):
        fit_shaft_bend(geometry, markers, OFFSETS, load_bend_settings(), (), weights)


def test_weighting_coerces_real_subclasses_to_float(contract_level: None) -> None:
    """A ``numbers.Real`` such as ``Fraction`` is stored as a float, not an object."""
    frac = ImpactWeighting(peak_gain=Fraction(4, 1), half_width_s=Fraction(1, 100))
    assert isinstance(frac.peak_gain, float)
    assert isinstance(frac.half_width_s, float)
    weights = impact_frame_weights(FRAMES, CONTACT, SAMPLE_RATE_HZ, frac)
    assert weights.dtype == np.float64
    assert weights[CONTACT] == pytest.approx(4.0)


NON_WEIGHTING_PROFILES: list[Any] = [
    SimpleNamespace(peak_gain=4.0, half_width_s=0.01),
    SimpleNamespace(peak_gain=-5.0, half_width_s=0.01),
    {"peak_gain": 4.0, "half_width_s": 0.01},
]


@pytest.mark.parametrize("weighting", NON_WEIGHTING_PROFILES)
def test_profile_requires_an_impact_weighting(
    weighting: Any, contract_level: None
) -> None:
    """A duck-typed profile would skip ``__post_init__`` and its range checks."""
    with pytest.raises(TypeError, match="ImpactWeighting"):
        impact_frame_weights(FRAMES, CONTACT, SAMPLE_RATE_HZ, weighting)


@pytest.mark.parametrize("path", ["", "   ", "\t"])
def test_empty_settings_path_fails_closed(path: str) -> None:
    """Only ``None`` selects the default file; a blank path is a caller error."""
    with pytest.raises(ValueError, match="empty"):
        load_impact_weighting(path)
    with pytest.raises(ValueError, match="empty"):
        load_bend_settings(path)


def test_non_object_settings_root_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_bend_settings(path)


def test_tiny_half_width_does_not_overflow(contract_level: None) -> None:
    """A near-zero half width is in contract; it must not emit overflow warnings."""
    tiny = ImpactWeighting(peak_gain=4.0, half_width_s=1e-200)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weights = impact_frame_weights(FRAMES, CONTACT, SAMPLE_RATE_HZ, tiny)
    assert weights[CONTACT] == pytest.approx(4.0)
    assert np.all((weights >= 1.0) & (weights <= 4.0))


NOISE_SIGMA_M = 1e-3  # 1 mm optical marker noise (audit F-05 envelope)
NOISY_SEEDS = (15443, 0, 1)
CLEAR_OF_CONTACT = 10  # frames on either side of the contact frame


def _noisy_markers(geometry: ChainGeometry, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Kicked markers with 1 mm Gaussian noise on every marker coordinate."""
    rng = np.random.default_rng(seed)
    markers, truth = _kicked_markers(geometry)
    return markers + rng.normal(0.0, NOISE_SIGMA_M, size=markers.shape), truth


def _tip_slope_error_deg(fit: BendFit, truth: np.ndarray, frame: int) -> float:
    """Absolute error of one frame's combined club-x tip slope, in degrees."""
    fitted = np.degrees(fit.bend[frame, :, 0].sum())
    return abs(fitted - np.degrees(truth[frame, :, 0].sum()))


@pytest.mark.parametrize("seed", NOISY_SEEDS)
def test_noise_keeps_the_weighted_contact_slope_in_envelope(
    geometry: ChainGeometry, seed: int
) -> None:
    """F-05: 1 mm marker noise must not blow up the weighted contact slope.

    One 1 mm head-marker spike moves the tip slope about 0.7 deg, so the
    weighted contact slope has to stay inside that envelope and still beat
    the unweighted fit there.
    """
    markers, truth = _noisy_markers(geometry, seed)
    settings = load_bend_settings()
    weights = impact_frame_weights(
        FRAMES, CONTACT, SAMPLE_RATE_HZ, load_impact_weighting()
    )
    plain = fit_shaft_bend(geometry, markers, OFFSETS, settings)
    weighted = fit_shaft_bend(geometry, markers, OFFSETS, settings, (), weights)
    assert plain.success
    assert weighted.success
    assert np.all(np.isfinite(weighted.bend))
    weighted_error = _tip_slope_error_deg(weighted, truth, CONTACT)
    assert weighted_error < 1.0
    assert weighted_error < _tip_slope_error_deg(plain, truth, CONTACT)
    assert weighted.rms_m[CONTACT] < plain.rms_m[CONTACT]


def test_weighting_leaves_off_contact_residuals_unchanged(
    geometry: ChainGeometry,
) -> None:
    """F-05: contact weighting must not degrade the off-contact residuals."""
    markers, _ = _noisy_markers(geometry, NOISY_SEEDS[0])
    settings = load_bend_settings()
    weights = impact_frame_weights(
        FRAMES, CONTACT, SAMPLE_RATE_HZ, load_impact_weighting()
    )
    plain = fit_shaft_bend(geometry, markers, OFFSETS, settings)
    weighted = fit_shaft_bend(geometry, markers, OFFSETS, settings, (), weights)
    off_contact = np.abs(np.arange(FRAMES) - CONTACT) > CLEAR_OF_CONTACT
    np.testing.assert_allclose(
        weighted.rms_m[off_contact], plain.rms_m[off_contact], rtol=0.05, atol=0.0
    )
    assert np.all(np.isfinite(weighted.marker_rms_m))


def test_two_shapes_per_plane_stay_identifiable_under_weighting(
    geometry: ChainGeometry,
) -> None:
    """F-05: two beam shapes per plane need four observable coordinates."""
    two_shape = dataclasses.replace(load_bend_settings(), shapes_per_plane=2)
    report = observability(geometry, OFFSETS, two_shape)
    assert report.strong_rank >= 2 * two_shape.shapes_per_plane
    markers, truth = _noisy_markers(geometry, NOISY_SEEDS[0])
    weights = impact_frame_weights(
        FRAMES, CONTACT, SAMPLE_RATE_HZ, load_impact_weighting()
    )
    fit = fit_shaft_bend(geometry, markers, OFFSETS, two_shape, (), weights)
    assert fit.success
    assert np.all(np.isfinite(fit.bend))
    assert _tip_slope_error_deg(fit, truth, CONTACT) < 1.0
    totals = fit.amplitudes.reshape(FRAMES, 2, two_shape.shapes_per_plane).sum(axis=2)
    bound = math.radians(two_shape.max_tip_slope_deg)
    assert np.abs(totals).max() <= bound * (1.0 + 1e-9)
