"""Independent timing checks around the canonical one-dimensional detector."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.motion_capture.reconstruct.analytics import SwingSeries, detect_events
from src.motion_capture.reconstruct.event_review import SpeedTrial, inspect_events
from src.shared.python.analysis.swing_events import detect_swing_events

pytestmark = pytest.mark.unit


def example() -> SwingSeries:
    speed = np.interp(
        np.arange(181),
        [0, 29, 30, 70, 103, 112, 114, 122, 140, 170, 180],
        [0, 0, 1, 3, 0.65, 0.45, 0.4, 0.63, 10, 0, 0],
    )
    empty = np.zeros_like(speed)
    return SwingSeries(
        10 + np.arange(len(speed)) / 100, empty, empty, empty, speed, empty
    )


def test_unchanged_reconstruction_and_bounded_grid() -> None:
    series = example()
    baseline = detect_events(series, 100)
    case = SpeedTrial.hand_3d("One", series, fps=100)
    assert case.unit == "m/s"
    assert case.start_s == 10
    rows = inspect_events(case)
    assert [(item.percent, item.quiet_ms) for item in rows] == list(
        product(range(1, 9), [50, 100, 150, 200, 250])
    )
    for row in rows:
        canonical = detect_swing_events(
            series.hand_speed_mps,
            100,
            quiet_fraction=row.percent / 100,
            quiet_s=row.quiet_ms / 1000,
        )
        assert row.frames == canonical
    default = next(r for r in rows if r.percent == 5 and r.quiet_ms == 150)
    assert default.frames.address == baseline.address_frame == 29
    assert default.frames.top == baseline.top_frame == 114
    assert default.frames.peak == baseline.peak_speed_frame == 140
    assert default.ratio == pytest.approx(85 / 26)
    assert default.reasons == ()
    assert detect_events(series, 100) == baseline


def test_slow_transition_passes_the_quiet_gate_but_is_not_a_backswing() -> None:
    rows = inspect_events(SpeedTrial.hand_3d("One", example(), fps=100))
    rejected = next(r for r in rows if r.percent == 7 and r.quiet_ms == 150)
    assert rejected.frames.address > 110
    assert rejected.frames.top == rejected.frames.address + 1
    assert "short_phase" in rejected.reasons
    assert rejected.ratio is None
    longer = next(r for r in rows if r.percent == 7 and r.quiet_ms == 250)
    assert longer.ratio == pytest.approx(85 / 26)


@pytest.mark.parametrize(
    "fault", ["no_quiet", "peak_tie", "top_tie", "search_edge", "peak_edge"]
)
def test_keep_candidates_without_claiming_supported_split(fault: str) -> None:
    series = example()
    speed = series.hand_speed_mps
    if fault == "no_quiet":
        speed[:30] = 1
    elif fault == "peak_tie":
        speed[160] = 10
    elif fault == "top_tie":
        speed[110] = speed[114]
    elif fault == "search_edge":
        speed[90] = 0.01
    else:
        speed[-1] = 12
    rows = inspect_events(SpeedTrial.hand_3d("One", series, fps=100))
    item = next(r for r in rows if r.percent == 5 and r.quiet_ms == 150)
    assert fault in item.reasons
    assert item.ratio is None


def test_input_is_a_snapshot_and_ratios_are_scale_invariant() -> None:
    series = example()
    a = SpeedTrial.hand_3d("One", series, fps=100)
    b = SpeedTrial.from_speed(
        "Two", series.time_s, series.hand_speed_mps * 4, fps=100, unit="rad/s"
    )
    series.hand_speed_mps[:] = 0
    assert inspect_events(a) == inspect_events(b)
    assert a.speed[140] == 10


@pytest.mark.parametrize("rate", [None, True, float("inf"), 0, 5000, 50])
def test_requires_a_matching_frame_rate(rate: float) -> None:
    with pytest.raises((ValueError, TypeError)):
        SpeedTrial.hand_3d("Trial", example(), fps=rate)


@pytest.mark.parametrize(
    "kind",
    [
        "short",
        "shape",
        "flat",
        "nan",
        "negative",
        "gap",
        "duplicate",
        "mask",
        "boolean",
        "complex",
    ],
)
def test_no_fill_or_coercion_of_missing_and_invalid_readings(kind: str) -> None:
    s = example()
    if kind == "short":
        s = replace(s, time_s=s.time_s[:2], hand_speed_mps=s.hand_speed_mps[:2])
    if kind == "shape":
        s = replace(s, hand_speed_mps=s.hand_speed_mps[:, None])
    if kind == "flat":
        s.hand_speed_mps[:] = 0
    if kind == "nan":
        s.hand_speed_mps[17] = np.nan
    if kind == "negative":
        s.hand_speed_mps[17] = -0.001
    if kind == "gap":
        s.time_s[35:] += 0.01
    if kind == "duplicate":
        s.time_s[14] = s.time_s[13]
    if kind == "mask":
        s = replace(s, hand_speed_mps=np.ma.masked_equal(s.hand_speed_mps, 0.4))
    if kind == "boolean":
        s = replace(s, hand_speed_mps=s.hand_speed_mps.astype(bool))
    if kind == "complex":
        s = replace(s, hand_speed_mps=s.hand_speed_mps.astype(complex))
    with pytest.raises((ValueError, TypeError)):
        SpeedTrial.hand_3d("Check", s, fps=100)


def test_reject_zero_padding_from_reconstruction() -> None:
    s = example()
    s.hand_speed_uncertainty_mps[0] = np.nan
    with pytest.raises(ValueError, match="uncertainty"):
        SpeedTrial.hand_3d("Partial", s, fps=100)
