"""Unit tests for recorded threshold spans (Issue #17745).

Every fixture is synthetic and public, so each expectation is reproducible without
capture data.
"""

from __future__ import annotations

import math

import pytest

from src.shared.python.contracts import PostconditionError, PreconditionError
from src.shared.python.swing_comparison import threshold_spans as spans

pytestmark = pytest.mark.unit

# Symmetric 7-sample hill, 10 ms apart, marked at the 12.0 reading.
VALUES = [1.0, 4.0, 9.0, 12.0, 9.0, 4.0, 1.0]
TIMES = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
EVENT = 3
T5 = [0.0, 0.01, 0.02, 0.03, 0.04]
# Flat plateau, uneven stamps, no dip that could end a walk.
PLATEAU = [5.0, 5.0, 10.0, 5.0, 5.0]
PLATEAU_T = [0.0, 0.004, 0.008, 0.028, 0.032]
WIDE_T = [0.0, 0.004, 0.008, 0.090, 0.094]
# Plateau with a null before and a NaN after the marked sample at index 2.
GAPPY = [1.0, None, 12.0, 9.0, float("nan"), 1.0]
GAPPY_T = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
V, T, OK = [1.0, 2.0], [0.0, 0.01], spans.STANDARD_FRACTIONS
FULL, PINCHED = spans.MAX_SPAN_S, 0.005


def test_half_band_reports_an_observed_span_with_flanking_samples() -> None:
    """At half the marked reading the hill spans one sample each way."""
    band = spans.measure_threshold_spans(VALUES, TIMES, EVENT, (0.5,))[0]

    assert band.level == pytest.approx(6.0)
    assert band.before.samples == 1
    assert band.before.duration_s == pytest.approx(0.01)
    assert band.before.resolved is True
    assert band.before.stop_reason == spans.STOP_CROSSING
    assert band.before.flank_index == 1
    assert band.after.flank_index == 5
    assert band.total_duration_s == pytest.approx(0.02)
    assert band.single_sample is False


def test_bands_scale_to_each_own_reading_and_detail_levels_are_subsets() -> None:
    """Doubling every reading doubles each level and leaves each width alone."""
    quiet = spans.measure_threshold_spans(VALUES, TIMES, EVENT, (0.9, 0.25, 0.5))
    loud = spans.measure_threshold_spans(
        [2.0 * value for value in VALUES], TIMES, EVENT, (0.9, 0.25, 0.5)
    )

    assert [band.fraction for band in quiet] == [0.9, 0.25, 0.5]
    assert [band.level for band in quiet] == pytest.approx([10.8, 3.0, 6.0])
    assert [band.level for band in loud] == pytest.approx(
        [2.0 * band.level for band in quiet]
    )
    assert [band.total_duration_s for band in loud] == [
        band.total_duration_s for band in quiet
    ]
    assert set(spans.NARROW_FRACTIONS) < set(spans.STANDARD_FRACTIONS)
    narrow = spans.measure_threshold_spans(VALUES, TIMES, EVENT, spans.NARROW_FRACTIONS)
    assert [band.fraction for band in narrow] == list(spans.NARROW_FRACTIONS)


def test_band_edges_are_inclusive_and_a_lone_sample_has_no_duration() -> None:
    """Equal readings stay inside; a band only the mark reaches reports no width."""
    edge = spans.measure_threshold_spans([1, 6, 12, 6, 1], T5, 2, (0.5,))[0]
    assert edge.level == pytest.approx(6.0)
    assert edge.before.samples == 1
    assert edge.after.samples == 1
    assert edge.total_duration_s == pytest.approx(0.02)

    lone = spans.measure_threshold_spans(VALUES, TIMES, EVENT, (0.9,))[0]
    assert lone.before.samples == 0
    assert lone.before.duration_s is None
    assert lone.after.duration_s is None
    assert lone.total_duration_s is None
    assert lone.single_sample is True
    assert lone.before.flank_index == 2


def test_the_marked_sample_is_not_assumed_to_be_the_peak() -> None:
    """A taller neighbour stays inside the band instead of ending it."""
    values = [2.0, 8.0, 12.0, 20.0, 2.0]
    band = spans.measure_threshold_spans(values, T5, 2, (0.75,))[0]

    assert band.level == pytest.approx(9.0)
    assert band.before.samples == 0
    assert band.before.stop_reason == spans.STOP_CROSSING
    assert band.after.samples == 1
    assert band.after.duration_s == pytest.approx(0.01)
    assert band.after.flank_index == 4


def test_noise_breaks_the_run_at_the_first_dip_only() -> None:
    """Consecutive means consecutive: a dip ends the run even if it recovers."""
    values = [3.0, 7.0, 3.0, 7.0, 12.0, 7.0, 3.0, 7.0, 3.0]
    times = [index * 0.01 for index in range(len(values))]
    band = spans.measure_threshold_spans(values, times, 4, (0.5,))[0]

    assert band.before.samples == 1
    assert band.before.flank_index == 2
    assert band.after.samples == 1
    assert band.after.flank_index == 6


@pytest.mark.parametrize(
    "case",
    [
        (PLATEAU, PLATEAU_T, FULL, spans.STOP_START, 8.0, spans.STOP_END, 24.0),
        (PLATEAU, PLATEAU_T, PINCHED, spans.STOP_WINDOW, 4.0, spans.STOP_WINDOW, None),
        (PLATEAU, WIDE_T, FULL, spans.STOP_START, 8.0, spans.STOP_GAP, None),
        (GAPPY, GAPPY_T, FULL, spans.STOP_NULL, None, spans.STOP_NULL, 10.0),
    ],
)
def test_the_walk_stops_where_the_record_runs_out(case):
    """Uneven stamps, a pinched window, a dropout and a null each report a lower bound
    instead of a measured crossing."""
    values, times, window, before, before_ms, after, after_ms = case
    band = spans.measure_threshold_spans(
        values, times, 2, (0.25,), window, max_sample_interval_s=0.05
    )[0]

    assert band.before.stop_reason == before
    assert band.after.stop_reason == after
    assert band.before.resolved is False
    assert band.after.resolved is False
    assert band.before.flank_index is None
    assert (band.before.duration_s is None) == (before_ms is None)
    assert (band.after.duration_s is None) == (after_ms is None)
    if before_ms is not None:
        assert 1000.0 * band.before.duration_s == pytest.approx(before_ms)
    if after_ms is not None:
        assert 1000.0 * band.after.duration_s == pytest.approx(after_ms)


@pytest.mark.parametrize(
    "case",
    [
        (0, 0.01, spans.STOP_CROSSING, 2),
        (2, None, spans.STOP_CROSSING, 5),
        (1, 0.01, spans.STOP_NULL, 4),
        (1, 0.01, spans.STOP_END, 4),
    ],
)
def test_an_incoherent_side_is_refused(case):
    """Counts, durations, flanks and stop reasons may not contradict each other."""
    with pytest.raises(PostconditionError):
        spans.SpanSide(*case)


@pytest.mark.parametrize(
    "values, times, event_index, fractions",
    [
        ([], [], 0, OK),
        (V, [0.0], 0, OK),
        (V, T, 2, OK),
        (V, T, -1, OK),
        (V, [0.0, 0.0], 0, OK),
        (V, [0.01, 0.0], 0, OK),
        (V, [0.0, math.inf], 0, OK),
        (V, [0.0, float("nan")], 0, OK),
        ([-1.0, 2.0], T, 0, OK),
        ([0.0, 2.0], T, 0, OK),
        ([1.0, None], T, 1, OK),
        ([1.0, "2.0"], T, 0, OK),
        ([1.0, True], T, 0, OK),
        ([1.0, math.inf], T, 0, OK),
        (V, T, 0, ()),
        (V, T, 0, (0.0,)),
        (V, T, 0, (1.5,)),
        (V, T, 0, (0.5, 0.5)),
    ],
)
def test_incompatible_input_fails_closed(values, times, event_index, fractions):
    """Incompatible signals are refused instead of drawing a wrong band."""
    with pytest.raises(PreconditionError):
        spans.measure_threshold_spans(values, times, event_index, fractions)


def test_malformed_search_limits_are_refused() -> None:
    """A limit that cannot bound a search is not a limit."""
    for bad in (0.0, -0.01, float("nan"), float("inf"), "wide"):
        with pytest.raises(PreconditionError):
            spans.measure_threshold_spans(V, T, 0, OK, bad, FULL)
        with pytest.raises(PreconditionError):
            spans.measure_threshold_spans(V, T, 0, OK, FULL, bad)


def test_defaults_match_shipped_event_bands_panel() -> None:
    """Python defaults match EventBands.tsx (50/75/90/95% and 10 ms max interval)."""
    assert spans.STANDARD_FRACTIONS == (0.50, 0.75, 0.90, 0.95)
    assert spans.MAX_SAMPLE_INTERVAL_S == 0.01


@pytest.mark.parametrize("pair", [(0.09, 0.1), (0.27, 0.3)])
def test_decimal_threshold_ties_stay_inside_band(pair: tuple[float, float]) -> None:
    """Inclusive ties rounded in binary float must not trigger a false crossing."""
    edge, mark = pair
    band = spans.measure_threshold_spans(
        [edge, mark, edge], [0.0, 0.002, 0.004], 1, (0.9,)
    )[0]

    assert band.before.samples == 1
    assert band.after.samples == 1
    assert band.total_duration_s == pytest.approx(0.004)
    assert band.before.stop_reason == spans.STOP_START
    assert band.after.stop_reason == spans.STOP_END
    assert band.before.resolved is False
    assert band.after.resolved is False


def test_exact_decimal_tie_sweep_excludes_none() -> None:
    """No exact two-decimal marked reading excludes its decimal-rounded band tie."""
    for hundredths in range(1, 2001):
        mark = hundredths / 100.0
        for fraction in spans.STANDARD_FRACTIONS:
            tie = float(f"{mark * fraction:.10f}")
            band = spans.measure_threshold_spans(
                [tie, mark, tie], [0.0, 0.002, 0.004], 1, (fraction,)
            )[0]
            assert band.before.samples == 1, (mark, fraction, tie)
            assert band.after.samples == 1, (mark, fraction, tie)


def test_nominal_sample_interval_ties_do_not_trigger_gap_stops() -> None:
    """Adjacent stamps spaced at 1/hz pass max_sample_interval_s = 1/hz."""
    for hz in range(100, 1001):
        period = 1.0 / hz
        times = [k * period for k in range(5)]
        band = spans.measure_threshold_spans(
            [1.0] * 5, times, 2, (0.5,), max_span_s=1.0, max_sample_interval_s=period
        )[0]
        assert band.before.stop_reason == spans.STOP_START, hz
        assert band.after.stop_reason == spans.STOP_END, hz


def test_worked_example_recording_b_matches_docs_and_ui() -> None:
    """Recording B from trace_review.md at 50% and 10 ms spans 4 samples / 30 ms."""
    values = [2, 5, 10, 9, 6, 4]
    times = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
    band = spans.measure_threshold_spans(
        values, times, 2, (0.5,), max_span_s=0.1, max_sample_interval_s=0.01
    )[0]

    assert band.before.samples == 1
    assert band.after.samples == 2
    assert band.total_duration_s == pytest.approx(0.03)
    assert band.before.stop_reason == spans.STOP_CROSSING
    assert band.after.stop_reason == spans.STOP_CROSSING


def test_window_edge_ulp_stays_inside_and_satisfies_postcondition() -> None:
    """A stamp right on the window edge with floating-point subtraction noise fits."""
    times = [0.0, 0.005, 0.01, 0.015]
    band = spans.measure_threshold_spans(
        [10.0, 10.0, 10.0, 10.0],
        times,
        2,
        (0.5,),
        max_span_s=0.01,
        max_sample_interval_s=0.01,
    )[0]
    assert band.before.samples == 2
    assert band.before.stop_reason == spans.STOP_START
    assert band.before.duration_s == pytest.approx(0.01)


def test_tiny_reading_underflowing_level_to_zero_is_refused() -> None:
    """A subnormal mark whose band underflows to 0.0 fails the precondition."""
    tiny = math.ulp(0.0)
    with pytest.raises(PreconditionError):
        spans.measure_threshold_spans([0.0, tiny, 0.0], [0.0, 0.01, 0.02], 1, (0.5,))


@pytest.mark.parametrize("bad_index", [1.0, None, True, False, "0"])
def test_non_integer_event_index_raises_precondition_error(bad_index: object) -> None:
    """event_index must be a real int, not float, None, bool, or str."""
    with pytest.raises(PreconditionError):
        spans.measure_threshold_spans(V, T, bad_index, OK)  # type: ignore[arg-type]
