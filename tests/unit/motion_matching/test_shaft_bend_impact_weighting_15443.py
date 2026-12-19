"""Impact-weighted shaft-bend fit (#15443 F9).

The F3 delivery audit traced about 0.9 deg of lost spin loft to fit error near
contact, where the head turns fastest relative to the shaft. Frame weights that
rise near the contact frame let the head markers there win against the
smoothness term. A sharp lead kick at contact is the synthetic case.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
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
    ChainGeometry,
    ImpactWeighting,
    fit_shaft_bend,
    impact_frame_weights,
    load_bend_settings,
    load_impact_weighting,
    marker_positions,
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
