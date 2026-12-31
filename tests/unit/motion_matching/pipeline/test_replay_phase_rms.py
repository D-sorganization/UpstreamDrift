"""Synthetic checks of replay phase scoring and the post-impact ratio."""

import numpy as np
import pytest

from src.shared.python.motion_matching.pipeline.replay_post_impact import (
    PhaseBoundaries,
    assert_post_impact_acceptance,
    phase_segment_rms,
    three_phase_marker_rms,
)

pytestmark = pytest.mark.unit

_TIMES = np.arange(6, dtype=float)
_SPLIT = PhaseBoundaries(1.0, 3.0, 1, 3)
_LABELS = ("HeadTop", "HeadFront")


def _check(pre: object, post: object) -> None:
    assert_post_impact_acceptance(
        {"phases": {"fd_rms_address_to_impact_m": pre, "fd_rms_after_impact_m": post}}
    )


@pytest.mark.parametrize(
    "bad", [None, True, np.nan, np.inf, -np.inf, -0.1, 10**400, "0.01"]
)
def test_missing_or_invalid_rms_is_never_an_acceptance(bad: object) -> None:
    with pytest.raises(ValueError, match="RMS"):
        _check(bad, 0.02)
    with pytest.raises(ValueError, match="RMS"):
        _check(0.02, bad)


def test_ratio_is_inclusive_and_requires_a_positive_reference() -> None:
    _check(0.02, 0.0)
    _check(np.float64(0.02), 0.04)
    with pytest.raises(AssertionError, match="post-impact RMS"):
        _check(0.02, np.nextafter(0.04, np.inf))
    with pytest.raises(ValueError, match="positive"):
        _check(0.0, 0.0)
    with pytest.raises(ValueError, match="RMS"):
        assert_post_impact_acceptance({"phases": None})


def test_binary_mask_selects_observations_instead_of_row_indices() -> None:
    errors = np.array([[0.03, np.nan], [np.nan, 0.04]] * 3)
    valid = np.isfinite(errors).astype(np.uint8)
    segments = phase_segment_rms(_LABELS, errors, valid, _TIMES, _SPLIT)
    global_rms = three_phase_marker_rms(_TIMES, errors, valid, _SPLIT)
    expected = np.sqrt((0.03**2 + 0.04**2) / 2)
    for phase in ("address_to_top", "top_to_impact", "after_impact"):
        assert segments[phase]["head"] == pytest.approx(expected)
        assert global_rms[f"fd_rms_{phase}_m"] == pytest.approx(expected)
        assert global_rms[f"{phase}_frames"] == 2


@pytest.mark.parametrize("bad", [np.nan, 2, -1])
def test_invalid_mask_cannot_include_unobserved_markers(bad: float) -> None:
    errors = np.ones((6, 2))
    mask = np.ones_like(errors)
    mask[1, 0] = bad
    with pytest.raises(ValueError, match="mask"):
        three_phase_marker_rms(_TIMES, errors, mask, _SPLIT)
    with pytest.raises(ValueError, match="mask"):
        phase_segment_rms(_LABELS, errors, mask, _TIMES, _SPLIT)
