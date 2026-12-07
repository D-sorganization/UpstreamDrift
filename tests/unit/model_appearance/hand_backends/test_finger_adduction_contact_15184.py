"""Unit tests for finger adduction contact solver (#15184, epic #15150)."""

from __future__ import annotations

import pytest

from src.shared.python.model_appearance.hand_backends.adduction_contact import (
    AdductionContactResult,
    FingerAdductionConfig,
    FingerSegmentEnvelope,
    measure_neighbor_finger_gaps,
    solve_finger_adduction_contact,
)

pytestmark = pytest.mark.unit


def _make_finger(
    name: str,
    x_m: float,
    radius_m: float = 0.008,
    length_scale: float = 1.0,
) -> FingerSegmentEnvelope:
    """Build a synthetic curled finger envelope at lateral offset ``x_m``."""
    return FingerSegmentEnvelope(
        finger_name=name,
        segment_centers_m=(
            (x_m, 0.035 * length_scale, -0.020),
            (x_m, 0.055 * length_scale, -0.045),
            (x_m, 0.065 * length_scale, -0.070),
        ),
        segment_radii_m=(radius_m + 0.001, radius_m, radius_m - 0.001),
        mcp_origin_m=(x_m, 0.0, 0.0),
        adduction_axis=(0.0, 0.0, 1.0),
    )


def test_measure_neighbor_finger_gaps_returns_expected_pairs() -> None:
    """Measure exact surface-to-surface gaps for three and four fingers."""
    # Middle radius = 0.008, distal radius = 0.007; at spacing 0.020 m,
    # middle-segment center distance is 0.020 m -> gap = 0.020 - 0.016 = 0.004 m.
    fingers = (
        _make_finger("index", -0.020),
        _make_finger("middle", 0.000),
        _make_finger("ring", 0.020),
        _make_finger("little", 0.040),
    )
    gaps_four = measure_neighbor_finger_gaps(fingers)
    assert set(gaps_four.keys()) == {"index-middle", "middle-ring", "ring-little"}
    for gap in gaps_four.values():
        assert gap == pytest.approx(0.004, abs=1e-9)

    gaps_three = measure_neighbor_finger_gaps(fingers[1:])
    assert set(gaps_three.keys()) == {"middle-ring", "ring-little"}


def test_solve_closes_wide_side_gaps_within_clearance_band() -> None:
    """Close spread fingers so neighbor gaps fall inside the target clearance band."""
    fingers = (
        _make_finger("middle", 0.000),
        _make_finger("ring", 0.021),
        _make_finger("little", 0.042),
    )
    config = FingerAdductionConfig()
    result = solve_finger_adduction_contact(fingers, config)

    assert isinstance(result, AdductionContactResult)
    assert result.passed is True
    assert result.min_gap_m >= 0.0
    assert result.min_gap_m >= config.target_clearance_m - 1e-6
    assert result.max_gap_m <= config.max_side_gap_m + 1e-6
    assert set(result.neighbor_gaps_m.keys()) == {"middle-ring", "ring-little"}


def test_solve_separates_penetrating_fingers_without_overlap() -> None:
    """Separate initially penetrating fingers to restore non-negative clearance."""
    # Spacing 0.013 m with 0.008 m middle radii gives -0.003 m penetration.
    fingers = (
        _make_finger("middle", 0.000),
        _make_finger("ring", 0.013),
        _make_finger("little", 0.032),
    )
    config = FingerAdductionConfig()
    result = solve_finger_adduction_contact(fingers, config)

    assert result.passed is True
    assert result.min_gap_m >= 0.0
    assert result.min_gap_m >= config.target_clearance_m - 1e-6
    assert result.max_gap_m <= config.max_side_gap_m + 1e-6


def test_solve_respects_adduction_joint_bounds() -> None:
    """Clamp adduction angles to configured bounds when fingers are too far apart."""
    fingers = (
        _make_finger("middle", 0.000),
        _make_finger("ring", 0.050),
        _make_finger("little", 0.100),
    )
    config = FingerAdductionConfig(
        min_adduction_rad=-0.10,
        max_adduction_rad=0.10,
    )
    result = solve_finger_adduction_contact(fingers, config)

    assert result.passed is False
    for angle in result.adduction_angles_rad.values():
        assert (
            config.min_adduction_rad - 1e-9 <= angle <= config.max_adduction_rad + 1e-9
        )
    assert result.max_gap_m > config.max_side_gap_m


def test_solve_preserves_zero_angles_when_already_in_band() -> None:
    """Leave fingers unmoved when initial neighbor gaps already satisfy clearance."""
    # Spacing 0.017 m with 0.008 m middle radii gives 0.001 m gap in [0.0005, 0.0015].
    fingers = (
        _make_finger("middle", 0.000),
        _make_finger("ring", 0.017),
        _make_finger("little", 0.034),
    )
    config = FingerAdductionConfig()
    result = solve_finger_adduction_contact(fingers, config)

    assert result.passed is True
    for angle in result.adduction_angles_rad.values():
        assert angle == pytest.approx(0.0, abs=1e-9)


def test_config_and_envelope_validation() -> None:
    """Reject invalid adduction configuration bounds and iteration counts."""
    with pytest.raises(ValueError):
        FingerAdductionConfig(target_clearance_m=-0.001)
    with pytest.raises(ValueError):
        FingerAdductionConfig(target_clearance_m=0.002, max_side_gap_m=0.001)
    with pytest.raises(ValueError):
        FingerAdductionConfig(min_adduction_rad=0.2, max_adduction_rad=-0.2)
    with pytest.raises(ValueError):
        FingerAdductionConfig(max_iters=0)
