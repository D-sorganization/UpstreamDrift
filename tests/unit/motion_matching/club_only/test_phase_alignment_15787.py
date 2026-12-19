"""Frozen capture-time to tour-phase alignment map (#15787 WP-2)."""

from __future__ import annotations

import pytest

from src.shared.python.motion_matching.club_only.phase_alignment import (
    EventAnchor,
    PhaseAlignmentMap,
    verify_phase_alignment_record,
)

pytestmark = pytest.mark.unit


def _valid_map() -> PhaseAlignmentMap:
    return PhaseAlignmentMap(
        (
            EventAnchor("address", 0.0, 0.0),
            EventAnchor("top", 1.0, 0.8, uncertainty_s=0.002),
            EventAnchor("impact", 1.2, 1.0),
            EventAnchor("finish", 2.0, 1.6),
        )
    )


def test_anchors_evaluate_exactly() -> None:
    m = _valid_map()
    assert m.evaluate(0.0) == pytest.approx(0.0)
    assert m.evaluate(1.0) == pytest.approx(0.8)
    assert m.evaluate(1.2) == pytest.approx(1.0)
    assert m.evaluate(2.0) == pytest.approx(1.6)


def test_piecewise_linear_between_anchors() -> None:
    m = _valid_map()
    # Segment top->impact slope = 0.2/0.2 = 1.0 (tour s per capture s).
    assert m.evaluate(1.1) == pytest.approx(0.9)
    # Segment address->top slope = 0.8.
    assert m.evaluate(0.5) == pytest.approx(0.4)
    assert m.segment_slope_at(1.1) == pytest.approx(1.0)
    assert m.segment_slope_at(0.5) == pytest.approx(0.8)


def test_non_monotone_capture_times_rejected() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        PhaseAlignmentMap(
            (
                EventAnchor("address", 0.0, 0.0),
                EventAnchor("top", 1.0, 0.8),
                EventAnchor("impact", 1.0, 1.0),
                EventAnchor("finish", 2.0, 1.6),
            )
        )


def test_non_monotone_tour_times_rejected() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        PhaseAlignmentMap(
            (
                EventAnchor("address", 0.0, 0.0),
                EventAnchor("top", 1.0, 0.8),
                EventAnchor("impact", 1.2, 0.8),
                EventAnchor("finish", 2.0, 1.6),
            )
        )


def test_slope_outside_bounds_rejected() -> None:
    # top->impact slope 0.2/0.05 = 4.0 exceeds default max 4.0? use tighter map.
    with pytest.raises(ValueError, match="slope"):
        PhaseAlignmentMap(
            (
                EventAnchor("address", 0.0, 0.0),
                EventAnchor("top", 1.0, 0.8),
                EventAnchor("impact", 1.05, 1.0),
                EventAnchor("finish", 2.0, 1.6),
            ),
            max_slope=2.0,
        )


def test_missing_canonical_event_rejected() -> None:
    with pytest.raises(ValueError, match="canonical"):
        PhaseAlignmentMap(
            (
                EventAnchor("address", 0.0, 0.0),
                EventAnchor("impact", 1.2, 1.0),
                EventAnchor("finish", 2.0, 1.6),
            )
        )


def test_reordered_canonical_events_rejected() -> None:
    with pytest.raises(ValueError, match="canonical"):
        PhaseAlignmentMap(
            (
                EventAnchor("top", 0.0, 0.0),
                EventAnchor("address", 1.0, 0.8),
                EventAnchor("impact", 1.2, 1.0),
                EventAnchor("finish", 2.0, 1.6),
            )
        )


@pytest.mark.parametrize("bad", [True, "1.0", None, float("nan"), float("inf"), -1.0])
def test_evaluate_rejects_bad_inputs(bad: object) -> None:
    m = _valid_map()
    with pytest.raises((TypeError, ValueError)):
        m.evaluate(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capture_time_s": True},
        {"capture_time_s": float("nan")},
        {"tour_time_s": float("inf")},
        {"tour_time_s": -0.1},
        {"uncertainty_s": -1.0},
        {"uncertainty_s": float("nan")},
    ],
)
def test_anchor_rejects_bad_values(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "name": "address",
        "capture_time_s": 0.0,
        "tour_time_s": 0.0,
    }
    base.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        EventAnchor(**base)  # type: ignore[arg-type]


def test_extrapolation_rejected() -> None:
    m = _valid_map()
    with pytest.raises(ValueError, match="capture_time_s"):
        m.evaluate(-0.1)
    with pytest.raises(ValueError, match="outside"):
        m.evaluate(2.1)


def test_record_round_trip() -> None:
    m = _valid_map()
    restored = PhaseAlignmentMap.from_record(m.to_record())
    assert restored.evaluate(1.1) == pytest.approx(0.9)
    assert restored.to_record() == m.to_record()


def test_verifier_passes_genuine_record() -> None:
    m = _valid_map()
    record = m.to_record()
    record["samples"] = [
        {"capture_time_s": 0.5, "tour_time_s": 0.4},
        {"capture_time_s": 1.1, "tour_time_s": 0.9},
    ]
    record["passed"] = True
    result = verify_phase_alignment_record(record)
    assert result.passed is True
    assert result.recomputed == ((0.5, pytest.approx(0.4)), (1.1, pytest.approx(0.9)))


def test_verifier_rejects_forged_sample_time() -> None:
    m = _valid_map()
    record = m.to_record()
    record["samples"] = [{"capture_time_s": 1.1, "tour_time_s": 0.5}]
    record["passed"] = True
    result = verify_phase_alignment_record(record)
    assert result.passed is False
    assert any("mismatch" in r for r in result.reasons)


def test_verifier_rejects_forged_pass_on_slope_violation() -> None:
    record = _valid_map().to_record()
    record["anchors"][2]["capture_time_s"] = 1.05  # slope 4.0 > max 2.0 below
    record["max_slope"] = 2.0
    record["passed"] = True
    record["samples"] = []
    result = verify_phase_alignment_record(record)
    assert result.passed is False
    assert any("slope" in r for r in result.reasons)
