"""Unit tests for spine coupling regional-fraction comparison (SPN-8c, #12755)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.spine import (
    AXIS_NAMES,
    AxisRegionalFractionReport,
    LinearCouplingLaw,
    RegionalFractionReport,
    SpinalLevel,
    SpinalRegion,
    compare_regional_fractions,
    coupling_law,
    restrict_to_levels,
)
from src.shared.python.spine.levels import levels_between

pytestmark = pytest.mark.unit

_TEST_CITE = "Invented test fixture, doi:10.0000/test table 1"


def _make_regional_law(
    law_id: str,
    lumbar_shares: tuple[float, float, float],
    *,
    independent: tuple[str, ...] = AXIS_NAMES,
    levels: tuple[SpinalLevel, ...] = tuple(SpinalLevel),
) -> LinearCouplingLaw:
    """Build a diagonal test law with exact per-axis lumbar/thoracic shares."""
    n_lumbar = sum(1 for lv in levels if lv.region is SpinalRegion.LUMBAR)
    n_thoracic = sum(1 for lv in levels if lv.region is SpinalRegion.THORACIC)
    n_phi = len(independent)
    matrices: dict[SpinalLevel, np.ndarray] = {}
    for lv in levels:
        mat = np.zeros((3, n_phi), dtype=float)
        for axis, lumbar_share in enumerate(lumbar_shares):
            if lv.region is SpinalRegion.LUMBAR and n_lumbar > 0:
                gain = lumbar_share / n_lumbar
            elif lv.region is SpinalRegion.THORACIC and n_thoracic > 0:
                gain = (1.0 - lumbar_share) / n_thoracic
            else:
                gain = 0.0
            mat[axis, axis % n_phi] = gain
        matrices[lv] = mat
    return LinearCouplingLaw(
        law_id=law_id,
        version="1",
        matrices=matrices,
        independent=independent,
        citation=_TEST_CITE,
    )


def test_regional_fraction_report_reproduces_reference_for_identical_law() -> None:
    """Comparing bruno2015_regional against itself yields < 1e-12 diffs on all axes."""
    ref = coupling_law("bruno2015_regional")
    report = compare_regional_fractions(ref, ref)

    assert isinstance(report, RegionalFractionReport)
    assert report.extracted_law_id == "bruno2015_regional"
    assert report.reference_law_id == "bruno2015_regional"
    assert len(report.axes) == 3
    assert report.max_abs_diff < 1e-12

    expected_lumbar = (0.51, 0.27, 0.17)
    for axis, exp_l in enumerate(expected_lumbar):
        row = report.axis_report(axis)
        assert isinstance(row, AxisRegionalFractionReport)
        assert row.axis == axis
        assert row.axis_name == AXIS_NAMES[axis]
        assert row.extracted_lumbar == pytest.approx(exp_l, abs=1e-12)
        assert row.extracted_thoracic == pytest.approx(1.0 - exp_l, abs=1e-12)
        assert abs(row.lumbar_diff) < 1e-12
        assert abs(row.thoracic_diff) < 1e-12

    lumbar_only = restrict_to_levels(
        ref, levels_between(SpinalLevel.L5_S1, SpinalLevel.L1_L2)
    )
    with pytest.raises(ValueError, match="thoracic"):
        compare_regional_fractions(lumbar_only, ref)


def test_regional_fraction_report_detects_known_shift() -> None:
    """Differences equal extracted minus reference across all three axes."""
    ref = coupling_law("bruno2015_regional")
    shifted = _make_regional_law(
        "shifted_fixture",
        (0.61, 0.22, 0.27),
        independent=("q_fe", "q_lb", "q_ar"),
    )

    report = compare_regional_fractions(shifted, ref)

    assert report.axis_report(0).lumbar_diff == pytest.approx(0.10, abs=1e-12)
    assert report.axis_report(0).thoracic_diff == pytest.approx(-0.10, abs=1e-12)
    assert report.axis_report(1).lumbar_diff == pytest.approx(-0.05, abs=1e-12)
    assert report.axis_report(2).lumbar_diff == pytest.approx(0.10, abs=1e-12)
    assert report.max_abs_diff == pytest.approx(0.10, abs=1e-12)


def test_regional_fraction_report_refuses_missing_region() -> None:
    """Laws missing lumbar or thoracic levels are rejected fail-closed."""
    ref = coupling_law("bruno2015_regional")
    thoracic_only = restrict_to_levels(
        ref, levels_between(SpinalLevel.T12_L1, SpinalLevel.T1_T2)
    )
    lumbar_only = restrict_to_levels(
        ref, levels_between(SpinalLevel.L5_S1, SpinalLevel.L1_L2)
    )

    with pytest.raises(ValueError, match="lumbar"):
        compare_regional_fractions(thoracic_only, ref)
    with pytest.raises(ValueError, match="thoracic"):
        compare_regional_fractions(ref, lumbar_only)


def test_regional_fraction_report_propagates_undefined_ratio() -> None:
    """An axis with zero total motion propagates ValueError from regional_fraction."""
    ref = coupling_law("bruno2015_regional")
    zero_ar_mats = {
        lv: np.diag(
            [0.51 / 5 if lv.region is SpinalRegion.LUMBAR else 0.49 / 12, 0.1, 0.0]
        )
        for lv in SpinalLevel
    }
    zero_ar = LinearCouplingLaw("zero_ar", "1", zero_ar_mats, AXIS_NAMES, _TEST_CITE)

    with pytest.raises(ValueError, match="denominator"):
        compare_regional_fractions(zero_ar, ref)


def test_regional_fraction_report_preconditions_and_axis_lookup() -> None:
    """Invalid types, non-finite/zero probe angles, and out-of-range axes raise."""
    ref = coupling_law("bruno2015_regional")

    with pytest.raises(TypeError, match="CouplingLaw"):
        compare_regional_fractions("not_a_law", ref)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CouplingLaw"):
        compare_regional_fractions(ref, object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="probe_angle_rad"):
        compare_regional_fractions(ref, ref, probe_angle_rad=0.0)
    with pytest.raises(ValueError, match="probe_angle_rad"):
        compare_regional_fractions(ref, ref, probe_angle_rad=float("nan"))

    report = compare_regional_fractions(ref, ref)
    with pytest.raises(ValueError, match="axis"):
        report.axis_report(3)


def test_regional_fraction_report_custom_phi_and_redacted_serialization() -> None:
    """Explicit per-axis phi is honoured and redacted outputs carry only safe fields."""
    ref = coupling_law("bruno2015_regional")
    phi_by_axis = {
        0: np.array([0.2, 0.0, 0.0]),
        1: np.array([0.0, 0.2, 0.0]),
        2: np.array([0.0, 0.0, 0.2]),
    }
    report = compare_regional_fractions(
        ref, ref, extracted_phi=phi_by_axis, reference_phi=phi_by_axis
    )

    payload = report.to_redacted_dict()
    assert set(payload.keys()) == {
        "extracted_law_id",
        "reference_law_id",
        "max_abs_diff",
        "axes",
    }
    assert len(payload["axes"]) == 3

    text = report.format_redacted()
    assert "bruno2015_regional" in text
    assert "flexion_extension" in text
    assert "lateral_bending" in text
    assert "axial_rotation" in text


def test_opensim_report_wrapper_wires_extractor_and_redacts_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine wrapper composes extract_coupling_law and never leaks model paths."""
    from src.engines.physics_engines.opensim.python.spine import (
        coupler_extraction,
        regional_fraction_report,
    )
    from src.engines.physics_engines.opensim.python.spine.inventory import (
        SpineInventory,
    )

    captured: dict[str, object] = {}

    def _fake_extract(
        model: object,
        inventory: object,
        *,
        law_id: str,
        version: str,
        citation: str,
    ) -> LinearCouplingLaw:
        captured["model"] = model
        captured["inventory"] = inventory
        captured["law_id"] = law_id
        assert version and citation
        return _make_regional_law(law_id, (0.51, 0.27, 0.17))

    monkeypatch.setattr(coupler_extraction, "extract_coupling_law", _fake_extract)
    inv = SpineInventory(
        model_id="bruno2015_fullbody_os4_v2",
        levels=(SpinalLevel.L5_S1,),
        neutral={SpinalLevel.L5_S1: np.eye(4)},
        joint_names={SpinalLevel.L5_S1: "L5_S1_IVDjnt"},
        coordinate_names={SpinalLevel.L5_S1: ("L5_S1_FE", "L5_S1_LB", "L5_S1_AR")},
        axis_alignment_deg={SpinalLevel.L5_S1: np.zeros(3)},
    )
    secret_path = "/private/owner/MaleFullBody.osim"

    report = regional_fraction_report.report_extracted_regional_fractions(
        secret_path,
        inv,
        reference_law_id="bruno2015_regional",
    )

    assert captured["model"] == secret_path
    assert captured["law_id"] == "bruno2015_fullbody_os4_v2_extracted"
    assert report.max_abs_diff < 1e-12
    assert secret_path not in report.format_redacted()
    assert secret_path not in str(report.to_redacted_dict())
