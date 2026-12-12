"""Markerless swing contracts; synthetic tracks qualify software only."""

from fractions import Fraction

import pytest

from src.shared.python.shadow_tracker.markerless_swing import (
    ClubSample,
    SlowMotionTimebase,
    SwingPhaseWindow,
    clean_club_track,
    ingest_note,
)

pytestmark = pytest.mark.unit

_SHA = "a" * 64


def _sample(frame, x, *, visibility=1.0):
    return ClubSample(
        frame_index=frame,
        shaft_base_xy=(x, 100.0),
        clubhead_xy=(x + 10.0, 110.0),
        visibility=visibility,
    )


def _timebase(**overrides):
    values = {"container_fps": Fraction(300), "playback_speed": Fraction(1, 10)}
    values.update(overrides)
    return SlowMotionTimebase(**values)


def _window():
    return SwingPhaseWindow(
        address=10, top=20, impact=30, finish=40, reviewed_by="owner review"
    )


@pytest.mark.parametrize(
    ("fps", "speed"),
    [
        (Fraction(0), Fraction(1, 10)),
        (Fraction(300), Fraction(0)),
        (Fraction(300), Fraction(11, 10)),
    ],
)
def test_timebase_rejects_invalid_rates(fps, speed):
    with pytest.raises(ValueError):
        SlowMotionTimebase(container_fps=fps, playback_speed=speed)


def test_timebase_maps_physical_time_only_after_a_declaration():
    timebase = _timebase()
    assert timebase.presentation_time_s(150) == Fraction(1, 2)
    assert timebase.physical_time_s(150) is None
    with pytest.raises(ValueError):
        _timebase(physical_time_verified=True)
    verified = _timebase(
        declared_by="broadcast overlay review", physical_time_verified=True
    )
    assert verified.physical_time_s(300) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "anchors", [(20, 20, 30, 40), (10, 30, 25, 40), (10, 20, 40, 35), (-1, 20, 30, 40)]
)
def test_phase_window_requires_strictly_increasing_anchors(anchors):
    with pytest.raises(ValueError):
        SwingPhaseWindow(
            address=anchors[0],
            top=anchors[1],
            impact=anchors[2],
            finish=anchors[3],
            reviewed_by="owner review",
        )


def test_phase_window_requires_reviewer_and_rejects_unreviewed_frames():
    with pytest.raises(ValueError):
        SwingPhaseWindow(address=1, top=2, impact=3, finish=4, reviewed_by=" ")
    window = _window()
    phases = [window.phase_at(frame) for frame in (10, 19, 20, 29, 30, 39)]
    expected = ["backswing", "backswing", "downswing", "downswing"]
    assert phases == expected + ["follow-through", "follow-through"]
    for frame in (9, 40):
        with pytest.raises(ValueError):
            window.phase_at(frame)


@pytest.mark.parametrize(
    "overrides",
    [
        {"shaft_base_xy": (0.0, 0.0), "clubhead_xy": (float("nan"), 0.0)},
        {"shaft_base_xy": (0.0, 0.0), "clubhead_xy": (1.0, 1.0), "visibility": 1.1},
    ],
)
def test_club_sample_rejects_invalid_geometry(overrides):
    with pytest.raises(ValueError):
        ClubSample(frame_index=0, **overrides)


def test_clean_rejects_invalid_inputs_and_windows():
    cases = (([], 5), ([_sample(1, 0.0), _sample(1, 10.0)], 5), ([_sample(0, 0.0)], 2))
    for samples, window in cases:
        with pytest.raises(ValueError):
            clean_club_track(samples, smoothing_window=window)


def test_clean_rejects_a_one_frame_spike():
    samples = [_sample(index, index * 10.0) for index in range(9)]
    spike = _sample(4, 40.0)
    samples[4] = ClubSample(
        frame_index=4,
        shaft_base_xy=spike.shaft_base_xy,
        clubhead_xy=(spike.clubhead_xy[0] + 80.0, spike.clubhead_xy[1]),
    )
    track = clean_club_track(
        samples, max_residual_px=20.0, max_gap_frames=0, smoothing_window=1
    )
    assert track.rejected_frame_indices == (4,)
    assert [s.frame_index for s in track.samples] == [0, 1, 2, 3, 5, 6, 7, 8]
    fast = [_sample(index, 100.0 * index * index) for index in range(7)]
    assert clean_club_track(fast, max_residual_px=20.0).rejected_frame_indices == ()


def test_clean_fills_only_short_gaps_and_drops_low_visibility():
    samples = [_sample(index, index * 10.0) for index in range(6) if index != 3]
    track = clean_club_track(samples, max_gap_frames=2, smoothing_window=1)
    assert track.interpolated_frame_indices == (3,)
    assert next(s for s in track.samples if s.frame_index == 3).shaft_base_xy == (
        pytest.approx((30.0, 100.0))
    )
    long_gap = [
        _sample(index, index * 10.0) for index in range(8) if index not in (3, 4)
    ]
    track = clean_club_track(long_gap, max_gap_frames=1, smoothing_window=1)
    assert track.interpolated_frame_indices == ()
    assert [s.frame_index for s in track.samples] == [0, 1, 2, 5, 6, 7]
    faded = [_sample(0, 0.0), _sample(1, 10.0, visibility=0.1), _sample(2, 20.0)]
    track = clean_club_track(
        faded, min_visibility=0.3, max_gap_frames=0, smoothing_window=1
    )
    assert track.rejected_frame_indices == (1,)
    assert [s.frame_index for s in track.samples] == [0, 2]


def test_smoothing_reduces_alternating_noise():
    samples = [
        _sample(index, 100.0 + (5.0 if index % 2 else -5.0)) for index in range(9)
    ]
    raw = [sample.clubhead_xy[0] for sample in samples]
    track = clean_club_track(samples, max_gap_frames=0, smoothing_window=5)
    smoothed = [sample.clubhead_xy[0] for sample in track.samples]
    assert max(abs(value - 110.0) for value in smoothed) < max(
        abs(value - 110.0) for value in raw
    )


def test_smoothing_does_not_average_across_uninterpolated_gaps():
    first = [_sample(index, 0.0) for index in range(5)]
    second = [_sample(index, 100.0) for index in range(10, 15)]
    track = clean_club_track(first + second, max_gap_frames=2, smoothing_window=5)
    xs = {sample.frame_index: sample.shaft_base_xy[0] for sample in track.samples}
    assert xs[4] == pytest.approx(0.0)
    assert xs[10] == pytest.approx(100.0)


def test_ingest_note_never_claims_unverified_time_or_publication():
    note = ingest_note(
        timebase=_timebase(), window=_window(), source_sha256=_SHA, frame_count=100
    )
    assert note["schema_version"] == "historical-capture/1.0.0"
    assert note["physical_time_verified"] is False
    assert note["publication_permitted"] is False
    assert note["biomechanical_claim"] is False
    assert note["qualification"] == "software_contract_only"
    assert note["timebase"]["physical_time_s"] is None
    for sha, frames in (("not-a-digest", 100), (_SHA, 39)):
        with pytest.raises(ValueError):
            ingest_note(
                timebase=_timebase(),
                window=_window(),
                source_sha256=sha,
                frame_count=frames,
            )


def test_ingest_note_accepts_a_capture_covering_the_half_open_window_exactly():
    note = ingest_note(
        timebase=_timebase(), window=_window(), source_sha256=_SHA, frame_count=40
    )
    assert note["frame_count"] == 40
    assert note["phase_anchors"] == {
        "address": 10,
        "top": 20,
        "impact": 30,
        "finish": 40,
    }
