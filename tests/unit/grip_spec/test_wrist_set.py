"""Bounded, roll-independent wrist-set prior (#16113, HRG-GB PR-1).

Wrist set is a shaft *tilt*; grip strength is a shaft *turn*. These tests pin that
separation, so a fit can no longer close a roll residual by inflating gamma (#13757).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.grip_spec.wrist_set import (
    ANATOMICAL_WRIST_SET_RANGE_DEG,
    DEFAULT_WRIST_SET_PRIOR,
    SHAFT_AXIS_UNIT,
    WRIST_SET_AXIS_UNIT,
    WristSetPrior,
    measure_wrist_set_deg,
    require_transverse_wrist_axis,
    resolve_wrist_set_deg,
    rotation_about_axis,
)

pytestmark = pytest.mark.unit

SHAFT = np.asarray(SHAFT_AXIS_UNIT, dtype=float)


def _roll(deg: float) -> np.ndarray:
    return rotation_about_axis(SHAFT, deg)


def _set(deg: float) -> np.ndarray:
    return rotation_about_axis(np.asarray(WRIST_SET_AXIS_UNIT, dtype=float), deg)


def test_prior_is_bounded_inside_anatomy_and_far_inside_the_full_circle() -> None:
    low, high = DEFAULT_WRIST_SET_PRIOR.bounds_deg
    assert (
        ANATOMICAL_WRIST_SET_RANGE_DEG[0]
        <= low
        < high
        <= ANATOMICAL_WRIST_SET_RANGE_DEG[1]
    )
    assert DEFAULT_WRIST_SET_PRIOR.half_width_deg < 45.0
    assert DEFAULT_WRIST_SET_PRIOR.mean_deg == pytest.approx(0.0)


@pytest.mark.parametrize("requested", [86.0, -92.0, 80.0, 92.0, 1000.0])
def test_the_hx_drift_cannot_be_stored_as_wrist_set(requested: float) -> None:
    low, high = DEFAULT_WRIST_SET_PRIOR.bounds_deg
    assert resolve_wrist_set_deg(requested) == pytest.approx(
        min(max(requested, low), high)
    )
    assert DEFAULT_WRIST_SET_PRIOR.contains(resolve_wrist_set_deg(requested))


@pytest.mark.parametrize("gamma", [-24.0, -7.5, 0.0, 3.2, 24.0])
def test_resolution_is_idempotent_inside_the_band(gamma: float) -> None:
    assert resolve_wrist_set_deg(gamma) == pytest.approx(gamma)
    assert resolve_wrist_set_deg(resolve_wrist_set_deg(gamma)) == pytest.approx(gamma)


def test_a_narrower_prior_clamps_earlier() -> None:
    prior = WristSetPrior(mean_deg=5.0, half_width_deg=10.0)
    assert resolve_wrist_set_deg(40.0, prior=prior) == pytest.approx(15.0)
    assert resolve_wrist_set_deg(-40.0, prior=prior) == pytest.approx(-5.0)


@pytest.mark.parametrize("roll_deg", [-80.0, -35.0, 0.0, 12.0, 41.0, 90.0, 155.0])
def test_shaft_roll_never_measures_as_wrist_set(roll_deg: float) -> None:
    assert measure_wrist_set_deg(_roll(roll_deg)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("roll_deg", [0.0, 17.0, -43.0, 86.0, 155.0])
@pytest.mark.parametrize("set_deg", [-22.0, 0.0, 6.5, 21.0])
def test_wrist_set_is_measured_independently_of_shaft_roll(
    set_deg: float, roll_deg: float
) -> None:
    assert measure_wrist_set_deg(_roll(roll_deg) @ _set(set_deg)) == pytest.approx(
        set_deg, abs=1e-9
    )


def test_sign_follows_the_anatomical_tilt_direction() -> None:
    assert measure_wrist_set_deg(_set(9.0)) > 0.0 > measure_wrist_set_deg(_set(-9.0))
    assert measure_wrist_set_deg(_set(9.0)) == pytest.approx(
        -measure_wrist_set_deg(_set(-9.0))
    )


def test_wrist_set_on_the_shaft_axis_is_refused() -> None:
    """The hand_frame convention — gamma about the shaft axis — is the defect itself."""
    with pytest.raises(ValueError, match="transverse"):
        require_transverse_wrist_axis(shaft_axis=SHAFT, wrist_axis=SHAFT)
    with pytest.raises(ValueError, match="transverse"):
        measure_wrist_set_deg(_set(10.0), wrist_axis=SHAFT)


@pytest.mark.parametrize(
    "bad", [math.nan, math.inf, -math.inf, True, "0", None, (0.0,)]
)
def test_invalid_wrist_set_value_is_rejected(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        resolve_wrist_set_deg(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean_deg": math.nan, "half_width_deg": 25.0},
        {"mean_deg": 0.0, "half_width_deg": -1.0},
        {"mean_deg": 0.0, "half_width_deg": 0.0},
        {"mean_deg": 0.0, "half_width_deg": math.inf},
        {"mean_deg": 90.0, "half_width_deg": 5.0},
        {"mean_deg": 0.0, "half_width_deg": 31.0},
        {"mean_deg": "0", "half_width_deg": 25.0},
    ],
)
def test_invalid_prior_configuration_is_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        WristSetPrior(**kwargs)


@pytest.mark.parametrize(
    "bad",
    [
        np.eye(3) * 0.5,  # scaled: det != 1
        np.eye(4),  # wrong shape
        [[1.0, 0.0]],  # wrong shape
        -np.eye(3),  # improper: det == -1
        # Unit shear: det == 1 and orthogonal-looking, but not orthonormal, so it
        # is the only case that pins the orthonormality guard on its own.
        np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_measurement_refuses_a_non_rotation(bad: Any) -> None:
    with pytest.raises(ValueError):
        measure_wrist_set_deg(bad)


def test_module_holds_no_named_person_or_private_capture_provenance() -> None:
    from src.shared.python.grip_spec import wrist_set as module

    text = Path(str(module.__file__)).read_text(encoding="utf-8").lower()
    assert (
        re.search(r"palmer|woods|nicklaus|watson|faldo|snow owl|d-sport", text) is None
    )
    assert re.search(r"/users/|[a-z]:\\users|\.fits\b|\.(csv|xlsx)\b", text) is None
