"""Frozen WP-2 phase alignment: single canonical map + forged-record verifier (#15787)."""

from __future__ import annotations

import pytest

from src.shared.python.motion_matching.club_only import (
    PhaseAlignmentMap as ExportedPhaseAlignmentMap,
)
from src.shared.python.motion_matching.club_only.calibration_and_phase import (
    PhaseAlignmentMap as CanonicalPhaseAlignmentMap,
)
from src.shared.python.motion_matching.club_only.phase_alignment import (
    PhaseAlignmentMap as PhaseAlignmentModuleMap,
    PhaseAlignmentVerification,
    phase_alignment_from_record,
    phase_alignment_to_record,
    verify_phase_alignment_record,
)

pytestmark = pytest.mark.unit


def _valid_map() -> CanonicalPhaseAlignmentMap:
    return CanonicalPhaseAlignmentMap(
        0.0, 0.8, 1.1, 1.8, phi_top=0.4, phi_impact=0.75, slope_min=0.1, slope_max=5.0
    )


def test_single_exported_phase_alignment_map_type() -> None:
    assert ExportedPhaseAlignmentMap is CanonicalPhaseAlignmentMap
    assert PhaseAlignmentModuleMap is CanonicalPhaseAlignmentMap


def test_anchors_evaluate_phase_exactly() -> None:
    m = _valid_map()
    assert m.evaluate_phase(0.0)[0] == pytest.approx(0.0)
    assert m.evaluate_phase(0.8)[0] == pytest.approx(0.4)
    assert m.evaluate_phase(1.1)[0] == pytest.approx(0.75)
    assert m.evaluate_phase(1.8)[0] == pytest.approx(1.0)
    assert 0.0 <= m.evaluate_phase(0.4)[0] <= 1.0


def test_piecewise_linear_between_anchors() -> None:
    m = _valid_map()
    assert m.evaluate_phase(0.4)[0] == pytest.approx(0.2)
    assert m.evaluate_phase(0.4)[1] == pytest.approx(0.5)


def test_non_monotone_times_rejected() -> None:
    with pytest.raises(ValueError, match="monotone"):
        CanonicalPhaseAlignmentMap(0.0, 0.8, 0.8, 1.8)


def test_slope_outside_bounds_rejected() -> None:
    with pytest.raises(ValueError, match="slope"):
        CanonicalPhaseAlignmentMap(
            0.0,
            0.8,
            0.9,
            1.8,
            phi_top=0.4,
            phi_impact=0.75,
            slope_min=0.4,
            slope_max=1.5,
        )


def test_disordered_phase_anchors_rejected() -> None:
    with pytest.raises(ValueError, match="phi"):
        CanonicalPhaseAlignmentMap(0.0, 0.8, 1.1, 1.8, phi_top=0.8, phi_impact=0.75)


@pytest.mark.parametrize(
    "field,value",
    [
        ("t_address_s", True),
        ("t_address_s", "0.0"),
        ("t_address_s", None),
        ("t_address_s", float("nan")),
        ("t_address_s", float("inf")),
        ("phi_top", True),
        ("phi_top", float("nan")),
        ("phi_top", 1.5),
        ("phi_top", 0.0),
        ("slope_min", 0.0),
        ("slope_min", -1.0),
        ("slope_max", float("inf")),
    ],
)
def test_construction_rejects_bad_inputs(field: str, value: object) -> None:
    kwargs: dict[str, object] = {
        "phi_top": 0.4,
        "phi_impact": 0.75,
        "slope_min": 0.1,
        "slope_max": 5.0,
    }
    times: list[object] = [0.0, 0.8, 1.1, 1.8]
    if field == "t_address_s":
        times[0] = value
    else:
        kwargs[field] = value
    with pytest.raises((TypeError, ValueError)):
        CanonicalPhaseAlignmentMap(*times, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, "0.4", None, float("nan"), float("inf")])
def test_evaluate_phase_rejects_bad_inputs(bad: object) -> None:
    m = _valid_map()
    with pytest.raises((TypeError, ValueError)):
        m.evaluate_phase(bad)  # type: ignore[arg-type]


def test_extrapolation_rejected() -> None:
    m = _valid_map()
    with pytest.raises(ValueError, match="outside"):
        m.evaluate_phase(-0.1)
    with pytest.raises(ValueError, match="outside"):
        m.evaluate_phase(1.9)


def test_record_round_trip() -> None:
    m = _valid_map()
    record = phase_alignment_to_record(m)
    restored = phase_alignment_from_record(record)
    assert restored == m
    assert restored.evaluate_phase(0.8)[0] == pytest.approx(0.4)


def test_verifier_passes_genuine_record() -> None:
    record = phase_alignment_to_record(_valid_map())
    record["samples"] = [{"t_s": 0.4, "phi": 0.2}, {"t_s": 1.1, "phi": 0.75}]
    record["passed"] = True
    result = verify_phase_alignment_record(record)
    assert result.passed is True
    assert result.recomputed[0][0] == pytest.approx(0.4)
    assert result.recomputed[0][1] == pytest.approx(0.2)


def test_verifier_rejects_forged_sample() -> None:
    record = phase_alignment_to_record(_valid_map())
    record["samples"] = [{"t_s": 0.4, "phi": 0.9}]
    record["passed"] = True
    result = verify_phase_alignment_record(record)
    assert result.passed is False
    assert any("mismatch" in r for r in result.reasons)


def test_verifier_rejects_forged_pass_on_slope_violation() -> None:
    record = phase_alignment_to_record(_valid_map())
    record["t_impact_s"] = 0.9
    record["slope_max"] = 1.5
    record["passed"] = True
    record["samples"] = []
    result = verify_phase_alignment_record(record)
    assert result.passed is False
    assert any("slope" in r for r in result.reasons)


@pytest.mark.parametrize(
    "bad_sample", [{"t_s": True, "phi": 0.2}, {"t_s": 0.4, "phi": float("nan")}]
)
def test_verifier_rejects_bad_sample_types(bad_sample: dict[str, object]) -> None:
    record = phase_alignment_to_record(_valid_map())
    record["samples"] = [bad_sample]
    with pytest.raises((TypeError, ValueError)):
        verify_phase_alignment_record(record)


def test_record_round_trip_with_negative_address_time() -> None:
    m = CanonicalPhaseAlignmentMap(-1.0, 0.0, 0.5, 1.0)
    record = phase_alignment_to_record(m)
    assert phase_alignment_from_record(record) == m


def test_verifier_passes_genuine_negative_time_sample() -> None:
    m = CanonicalPhaseAlignmentMap(-1.0, 0.0, 0.5, 1.0)
    record = phase_alignment_to_record(m)
    record["samples"] = [{"t_s": -0.5, "phi": m.evaluate_phase(-0.5)[0]}]
    record["passed"] = True
    result = verify_phase_alignment_record(record)
    assert result.passed is True


def test_record_layer_refuses_slope_min_below_canonical_alone() -> None:
    forged = phase_alignment_to_record(_valid_map())
    forged["slope_min"] = 1.0e-4
    with pytest.raises(ValueError, match="slope_min"):
        phase_alignment_from_record(forged)
    forged["samples"] = [{"t_s": 0.4, "phi": 0.2}]
    forged["passed"] = True
    assert verify_phase_alignment_record(forged).passed is False


def test_record_layer_refuses_slope_max_above_canonical_alone() -> None:
    forged = phase_alignment_to_record(_valid_map())
    forged["slope_max"] = 500.0
    with pytest.raises(ValueError, match="slope_max"):
        phase_alignment_from_record(forged)


def test_verifier_rejects_forged_slow_segment_via_lowered_slope_min() -> None:
    forged_slow = {
        "t_address_s": 0.0,
        "t_top_s": 100.0,
        "t_impact_s": 100.5,
        "t_finish_s": 101.0,
        "phi_top": 0.4,
        "phi_impact": 0.75,
        "slope_min": 1.0e-4,
        "slope_max": 5.0,
        "samples": [{"t_s": 50.0, "phi": 0.2}],
        "passed": True,
    }
    assert verify_phase_alignment_record(forged_slow).passed is False


def test_record_round_trip_tighter_valid_slope_bounds() -> None:
    strict = CanonicalPhaseAlignmentMap(
        0.0, 0.8, 1.1, 1.8, phi_top=0.4, phi_impact=0.75, slope_min=0.25, slope_max=4.0
    )
    assert phase_alignment_from_record(phase_alignment_to_record(strict)) == strict


def test_record_layer_refuses_self_declared_slope_envelope() -> None:
    forged = phase_alignment_to_record(_valid_map())
    forged["slope_min"] = 1.0e-4
    forged["slope_max"] = 500.0
    forged["passed"] = True
    with pytest.raises(ValueError, match="slope"):
        phase_alignment_from_record(forged)
    verdict = verify_phase_alignment_record(forged)
    assert verdict.passed is False
    assert any("slope" in reason for reason in verdict.reasons)


def test_verifier_refuses_record_without_samples() -> None:
    record = phase_alignment_to_record(_valid_map())
    record["passed"] = True
    result = verify_phase_alignment_record(record)
    assert result.passed is False
    assert result.recomputed == ()
    assert any("sample" in reason for reason in result.reasons)


@pytest.mark.parametrize("kwargs", [{"rel_tol": 1.0}, {"abs_tol": 1.0e-6}])
def test_verifier_refuses_widened_tolerances(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="tol"):
        verify_phase_alignment_record(phase_alignment_to_record(_valid_map()), **kwargs)


def test_record_layer_wraps_oversized_integer_as_value_error() -> None:
    record = phase_alignment_to_record(_valid_map())
    record["t_top_s"] = 10**400
    with pytest.raises(ValueError, match="t_top_s"):
        phase_alignment_from_record(record)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"passed": True, "reasons": ("contradiction",)},
        {"passed": True, "reasons": ["mutable"]},
        {"passed": False, "reasons": ()},
    ],
)
def test_verification_dto_refuses_contradiction_and_mutable_reasons(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        PhaseAlignmentVerification(recomputed=(), **kwargs)  # type: ignore[arg-type]


def test_evaluate_phase_is_exact_at_interior_knot() -> None:
    m = CanonicalPhaseAlignmentMap(0.0, 0.3, 0.7, 1.4, phi_top=0.7, phi_impact=0.75)
    assert m.evaluate_phase(0.3)[0] == 0.7
