"""Analytic two-swing comparison checks. Synthetic data only."""

import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from src.shared.python.momentum.core import synthetic_fixture, trend
from src.shared.python.momentum.core.compare import (
    EVENTS,
    BodyScale,
    Swing,
    compare,
    synthetic_pair,
    to_wire,
)

pytestmark = pytest.mark.unit


def trace(result, name):
    return next(t for t in result.traces if t.key == name)


def test_identical_swings_have_zero_difference():
    subject, _ = synthetic_pair()
    result = compare(subject, subject, samples_per_phase=10)
    assert len(result.phase) == 10 * (len(EVENTS) - 1) + 1
    for item in result.traces:
        finite = [v for v in item.difference if v is not None]
        np.testing.assert_allclose(finite, 0, atol=1e-9)
        assert item.score in (None, 0.0)


def test_event_alignment_removes_a_pure_time_stretch():
    subject, reference = synthetic_pair(gain=1.0, stretch=2.0)
    result = compare(subject, reference, samples_per_phase=10)
    np.testing.assert_allclose(
        np.array(result.reference_time), 2 * np.array(result.subject_time), atol=1e-9
    )
    assert result.subject_frame == result.reference_frame
    item = trace(result, "legs.angular_momentum.z")
    np.testing.assert_allclose(item.difference, 0, atol=1e-9)


def test_gain_is_reported_and_ranked():
    subject, reference = synthetic_pair(gain=1.5)
    result = compare(subject, reference, samples_per_phase=10)
    item = trace(result, "legs.angular_momentum.z")
    np.testing.assert_allclose(item.subject, 1.5 * np.array(item.reference), atol=1e-9)
    assert item.score is not None and item.score > 0
    scores = [trace(result, key).score for key in result.ranking]
    assert scores == sorted(scores, reverse=True)


def test_body_size_normalisation():
    subject, reference = synthetic_pair(gain=4.0)
    big = replace(subject, scale=BodyScale(100.0, 2.0, False))
    small = replace(reference, scale=BodyScale(100.0, 1.0, True))
    item = trace(compare(big, small, samples_per_phase=5), "legs.angular_momentum.z")
    np.testing.assert_allclose(item.difference_normalised, 0, atol=1e-12)
    assert item.normalised_unit == "1/s" and item.estimated


def test_untrusted_load_is_null_not_zero():
    subject, reference = synthetic_pair()
    frames = subject.visuals.frames
    frames = tuple(replace(f, interfaces={}) if f.time > 0.5 else f for f in frames)
    cut = replace(subject, visuals=replace(subject.visuals, frames=frames))
    result = compare(cut, reference, samples_per_phase=10)
    item = trace(result, "hands.moment.z")
    assert item.difference[0] is not None and item.difference[-1] is None
    assert not item.determinable
    wire = json.loads(json.dumps(to_wire(result), allow_nan=False))
    assert wire["version"] == 1 and wire["subject"]["version"] == 1


def test_preconditions():
    subject, reference = synthetic_pair()
    with pytest.raises(ValueError, match="positive"):
        BodyScale(0.0, 1.8, False)
    with pytest.raises(ValueError, match="events"):
        Swing(subject.visuals, {"address": 0.0}, subject.scale, 0.01)
    with pytest.raises(ValueError, match="events"):
        replace(subject, events={**subject.events, "top": 99.0})
    other = replace(synthetic_fixture(11), h_ref=subject.visuals.h_ref)
    frame = replace(other.frames[0], groups={})
    bad = replace(other, frames=(frame,) + other.frames[1:])
    with pytest.raises(ValueError, match="groups"):
        compare(replace(subject, visuals=bad), reference)


def test_swing_answers_for_its_own_error_inputs():
    subject, _ = synthetic_pair()
    floored = replace(subject, floors={"hands": (3.0, 4.0)})
    assert floored.floor("hands", "force") == 3.0
    assert floored.floor("hands", "moment") == 4.0
    assert floored.floor("hands", "linear_momentum") == 0.0
    assert floored.floor("thoracic", "force") == 0.0
    assert len(floored.loads("hands")) == len(floored.visuals.frames)
    assert floored.loads("missing") == []
    guessed = replace(subject, scale=BodyScale(80.0, 1.8, True))
    assert guessed.estimated


def close(actual, expected):
    """Equality relative to the largest expected value."""
    atol = 1e-12 * float(np.max(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_synthetic_pair_keeps_its_analytic_balance():
    gain, stretch = 1.5, 2.0
    swings = synthetic_pair(gain=gain, stretch=stretch)
    base = synthetic_fixture()
    t = np.array([f.time for f in base.frames])
    for swing, k, s in zip(swings, (gain, 1.0), (1.0, stretch), strict=True):
        visuals = swing.visuals
        close([f.time for f in visuals.frames], s * t)
        for mode, peak in visuals.h_ref.items():
            close(peak, k * base.h_ref[mode])
            for field_name in ("vector", "rate"):
                parts = [
                    sum(
                        getattr(g.angular[mode], field_name)[2]
                        for g in f.groups.values()
                    )
                    for f in visuals.frames
                ]
                whole = [
                    getattr(f.whole.angular[mode], field_name)[2]
                    for f in visuals.frames
                ]
                close(parts, whole)
            legs = [f.groups["legs"].angular[mode] for f in visuals.frames]
            close([a.vector[2] for a in legs], k * (2 + np.cos(6 * t)))
            rate = -6 * k / s * np.sin(6 * t)
            close([a.rate[2] for a in legs], rate)
            close([a.magnitude_rate for a in legs], rate)
            for f in visuals.frames:
                for g in (*f.groups.values(), f.whole):
                    item = g.angular[mode]
                    assert item.trend == trend(item.magnitude_rate, peak)
        close(
            [f.interfaces["hands"].moment for f in visuals.frames],
            [f.groups["club"].angular["group_com"].rate for f in visuals.frames],
        )


def with_members(swing, members, frames=slice(None)):
    """Swing with the named groups' membership replaced in the chosen frames."""
    out = list(swing.visuals.frames)
    out[frames] = [
        replace(
            f,
            groups={
                name: replace(g, members=members.get(name, g.members))
                for name, g in f.groups.items()
            },
        )
        for f in out[frames]
    ]
    return replace(swing, visuals=replace(swing.visuals, frames=tuple(out)))


@pytest.mark.parametrize("frames", [slice(None), slice(-1, None)])
def test_same_group_names_with_different_members_are_rejected(frames):
    subject, reference = synthetic_pair()
    swapped = with_members(subject, {"legs": ("hips",), "hips": ("legs",)}, frames)
    with pytest.raises(ValueError, match="groups"):
        compare(swapped, reference)
    with pytest.raises(ValueError, match="groups"):
        compare(reference, swapped)


def test_member_order_does_not_change_the_partition():
    subject, reference = synthetic_pair()
    first = with_members(subject, {"legs": ("thigh", "shank")})
    second = with_members(reference, {"legs": ("shank", "thigh")})
    assert compare(first, second, samples_per_phase=5).traces


NAN, INF = float("nan"), float("inf")


def scale_with(**changes):
    return BodyScale(**{"mass_kg": 80.0, "height_m": 1.8, "estimated": False} | changes)


@pytest.mark.parametrize("name", ["mass_kg", "height_m"])
@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        ("1", TypeError),
        (NAN, ValueError),
        (INF, ValueError),
        (-1.0, ValueError),
    ],
)
def test_body_scale_rejects_bad_numbers(name, value, error):
    with pytest.raises(error, match=name):
        scale_with(**{name: value})


@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        (None, TypeError),
        (NAN, ValueError),
        (INF, ValueError),
        (-0.01, ValueError),
    ],
)
def test_swing_rejects_bad_uncertainty_and_floors(value, error):
    subject, _ = synthetic_pair()
    with pytest.raises(error, match="timing_sigma_s"):
        replace(subject, timing_sigma_s=value)
    for floor in ((value, 1.0), (1.0, value)):
        with pytest.raises(error, match="floors"):
            replace(subject, floors={"hands": floor})


@pytest.mark.parametrize("event", ["address", "top", "finish"])
@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        ("0.4", TypeError),
        (NAN, ValueError),
        (INF, ValueError),
        (-INF, ValueError),
    ],
)
def test_swing_rejects_bad_event_times(event, value, error):
    subject, _ = synthetic_pair()
    with pytest.raises(error, match="events"):
        replace(subject, events={**subject.events, event: value})


@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        (2.5, TypeError),
        (NAN, TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_compare_needs_a_positive_integer_sample_count(value, error):
    subject, reference = synthetic_pair()
    with pytest.raises(error, match="samples_per_phase"):
        compare(subject, reference, samples_per_phase=value)


@pytest.mark.parametrize("name", ["gain", "stretch"])
@pytest.mark.parametrize("value, error", [(True, TypeError), (INF, ValueError)])
def test_synthetic_pair_rejects_bad_factors(name, value, error):
    with pytest.raises(error, match=name):
        synthetic_pair(**{name: value})


def test_numpy_scalars_are_valid_numbers():
    subject, reference = synthetic_pair()
    swing = replace(
        subject,
        scale=scale_with(mass_kg=np.float32(80), height_m=np.int64(2)),
        timing_sigma_s=np.float64(0),
        floors={"hands": (np.int64(0), np.float32(1))},  # type: ignore[dict-item]
    )
    two = np.int64(2)
    assert compare(swing, reference, samples_per_phase=two).traces  # type: ignore[arg-type]


def test_narrow_numpy_sample_count_keeps_every_event_knot():
    pair = synthetic_pair()
    narrow = compare(*pair, samples_per_phase=np.int8(60))  # type: ignore[arg-type]
    assert narrow.phase == compare(*pair, samples_per_phase=60).phase
    assert len(narrow.phase) == 60 * (len(EVENTS) - 1) + 1
    assert narrow.phase[::60] == tuple(range(len(EVENTS)))


def with_frames(swing, transform):
    """Swing with transform applied to every frame (or frame index)."""
    frames = tuple(transform(i, f) for i, f in enumerate(swing.visuals.frames))
    return replace(swing, visuals=replace(swing.visuals, frames=frames))


def test_missing_load_after_determinable_start_is_not_determinable():
    subject, reference = synthetic_pair(gain=1)

    def determinable(swing):
        return with_frames(
            swing,
            lambda i, f: replace(
                f,
                interfaces={
                    name: replace(load, determinable=True)
                    for name, load in f.interfaces.items()
                },
            ),
        )

    subject, reference = determinable(subject), determinable(reference)
    kept = with_frames(
        subject, lambda i, f: replace(f, interfaces={}) if f.time > 0.5 else f
    )
    result = compare(kept, reference, samples_per_phase=10)
    item = trace(result, "hands.moment.z")
    assert item.difference[0] is not None and item.difference[-1] is None
    assert not item.determinable


@pytest.mark.parametrize(
    "value, error",
    [
        (NAN, ValueError),
        (INF, ValueError),
        (True, TypeError),
        ("0.5", TypeError),
    ],
)
def test_bad_frame_time_is_rejected_before_interpolation(value, error):
    subject, reference = synthetic_pair(gain=1)
    bad = with_frames(subject, lambda i, f: replace(f, time=value) if i == 60 else f)
    with pytest.raises(error, match="time"):
        compare(bad, reference, samples_per_phase=20)
    with pytest.raises(error, match="time"):
        compare(subject, bad, samples_per_phase=20)


@pytest.mark.parametrize("kind", ["duplicate", "decreasing", "reversed"])
def test_nonincreasing_frame_times_are_rejected(kind):
    subject, reference = synthetic_pair(gain=1)
    frames = list(subject.visuals.frames)
    if kind == "duplicate":
        frames[60] = replace(frames[60], time=frames[59].time)
    elif kind == "decreasing":
        frames[60] = replace(frames[60], time=frames[59].time - 0.001)
    else:
        frames[40:81] = frames[40:81][::-1]
    bad = replace(subject, visuals=replace(subject.visuals, frames=tuple(frames)))
    with pytest.raises(ValueError, match="increasing"):
        compare(bad, reference, samples_per_phase=20)


@pytest.mark.parametrize(
    "value, error, where",
    [
        (True, TypeError, "linear"),
        ("1", TypeError, "linear"),
        (NAN, ValueError, "linear"),
        (INF, ValueError, "moment"),
        (True, TypeError, "angular"),
    ],
)
def test_bad_vector_component_is_rejected_before_interpolation(value, error, where):
    subject, reference = synthetic_pair(gain=1)

    def break_frame(i, f):
        if i != 60:
            return f
        if where == "linear":
            groups = {
                **f.groups,
                "legs": replace(f.groups["legs"], linear=(value, 0.0, 0.0)),
            }
            return replace(f, groups=groups)
        if where == "moment":
            return replace(
                f,
                interfaces={
                    "hands": replace(f.interfaces["hands"], moment=(0.0, value, 0.0))
                },
            )
        angular = f.whole.angular["system_com"]
        whole = replace(
            f.whole,
            angular={
                **f.whole.angular,
                "system_com": replace(angular, vector=(value, 0.0, 0.0)),
            },
        )
        return replace(f, whole=whole)

    bad = with_frames(subject, break_frame)
    with pytest.raises(error, match=where):
        compare(bad, reference, samples_per_phase=20)


def test_numpy_body_scale_survives_strict_json():
    subject, reference = synthetic_pair()
    swing = replace(subject, scale=BodyScale(np.float32(80), np.int64(2), False))  # type: ignore[arg-type]
    result = compare(swing, reference, samples_per_phase=2)
    wire = json.loads(json.dumps(to_wire(result), allow_nan=False))
    assert wire["subject_scale"] == {
        "mass_kg": 80.0,
        "height_m": 2.0,
        "estimated": False,
    }


def strict_round_trip(result):
    return json.loads(json.dumps(to_wire(result), allow_nan=False))


def at_frame(swing, index, **changes):
    """Swing with one frame's fields replaced."""
    return with_frames(swing, lambda i, f: replace(f, **changes) if i == index else f)


def with_legs(swing, index, **changes):
    """Swing with the legs group replaced in one frame."""
    groups = swing.visuals.frames[index].groups
    legs = replace(groups["legs"], **changes)
    return at_frame(swing, index, groups={**groups, "legs": legs})


@pytest.mark.parametrize("name", ["gain", "stretch"])
def test_numpy_fixture_factors_survive_strict_json(name):
    pair = synthetic_pair(**{name: np.float32(1.25)})  # type: ignore[arg-type]
    wire = strict_round_trip(compare(*pair, samples_per_phase=2))
    native = synthetic_pair(**{name: 1.25})
    assert wire == strict_round_trip(compare(*native, samples_per_phase=2))


@pytest.mark.parametrize("linear", [(np.float32(0),) * 3, np.zeros(3, np.float32)])
def test_numpy_source_numbers_survive_strict_json(linear):
    subject, reference = synthetic_pair(gain=1)
    time = np.float32(subject.visuals.frames[60].time)
    swing = at_frame(with_legs(subject, 60, linear=linear), 60, time=time)
    peaks = {k: np.float32(v) for k, v in swing.visuals.h_ref.items()}
    visuals = replace(swing.visuals, h_ref=peaks, filter_window=np.int64(0))
    swing = replace(swing, visuals=visuals)
    result = compare(swing, reference, samples_per_phase=2)
    wire = strict_round_trip(result)["subject"]
    assert wire["frames"][60]["time"] == float(time)
    assert wire["frames"][60]["groups"]["legs"]["linear"] == [0.0, 0.0, 0.0]
    assert wire["h_ref"] == {k: float(v) for k, v in peaks.items()}
    # the caller's payload is not rewritten
    assert result.subject.frames[60].time is time


@pytest.mark.parametrize(
    "value, error", [(NAN, ValueError), (INF, ValueError), (1j, TypeError)]
)
def test_unconsumed_payload_values_are_rejected_at_the_boundary(value, error):
    subject, reference = synthetic_pair(gain=1)
    angular = subject.visuals.frames[60].groups["legs"].angular
    group_com = replace(angular["group_com"], vector=(value, 0.0, 0.0))
    bad = with_legs(subject, 60, angular={**angular, "group_com": group_com})
    with pytest.raises(error, match="group_com"):
        compare(bad, reference, samples_per_phase=2)
    with pytest.raises(error, match="group_com"):
        compare(subject, bad, samples_per_phase=2)


@pytest.mark.parametrize("kind", [int, np.uint8, np.uint16, np.uint32, np.uint64])
def test_unsigned_timing_uncertainty_matches_python_int(kind):
    subject, reference = synthetic_pair()

    def scored(sigma):
        swing = replace(subject, timing_sigma_s=sigma)
        result = compare(swing, reference, samples_per_phase=4)
        return trace(result, "legs.angular_momentum.z")

    item = scored(kind(1))
    assert item == scored(1.0)
    # a one second shift clamps to the ends, so the negative probe must matter
    assert item.score == pytest.approx(0.20917942880251542)


@pytest.mark.parametrize("kind", [int, np.int64, np.uint64])
@pytest.mark.parametrize("name", ["mass_kg", "height_m"])
def test_large_integer_scale_keeps_its_value(kind, name):
    value = 2**53 + 1
    subject, reference = synthetic_pair(gain=1)
    swing = replace(subject, scale=scale_with(**{name: kind(value)}))
    wire = strict_round_trip(compare(swing, reference, samples_per_phase=2))
    assert wire["subject_scale"][name] == value
    assert isinstance(wire["subject_scale"][name], int)


@pytest.mark.parametrize("name", ["mass_kg", "height_m"])
@pytest.mark.parametrize(
    "value", [Fraction(1, 3), 1e308, 5e-324, 10**400], ids=["third", "hi", "lo", "big"]
)
def test_body_scale_rejects_unsupported_numbers(name, value):
    with pytest.raises(ValueError, match=name):
        scale_with(**{name: value})


@pytest.mark.parametrize("gain", [1e158, 1e-158])
def test_source_vectors_outside_the_supported_range_are_rejected(gain):
    with pytest.raises(ValueError, match="magnitude"):
        compare(*synthetic_pair(gain=gain), samples_per_phase=2)


@pytest.mark.parametrize("value", [1e158, 5e-324, 10**400], ids=["hi", "lo", "big"])
def test_floors_outside_the_supported_range_are_rejected(value):
    subject, _ = synthetic_pair()
    with pytest.raises(ValueError, match="floors"):
        replace(subject, floors={"hands": (value, 1.0)})


def test_frame_times_too_close_to_interpolate_are_rejected():
    subject, reference = synthetic_pair(gain=1)
    first = subject.visuals.frames[0].time
    assert first == 0.0
    bad = at_frame(subject, 1, time=5e-324)
    with pytest.raises(ValueError, match="time"):
        compare(bad, reference, samples_per_phase=2)


def test_extreme_supported_ranges_keep_finite_scores():
    subject, reference = synthetic_pair(gain=1e95)
    tiny = scale_with(mass_kg=1e-30, height_m=1e-30)
    result = compare(replace(subject, scale=tiny), reference, samples_per_phase=2)
    item = trace(result, "legs.angular_momentum.z")
    assert item.score is not None and np.isfinite(item.score)
    assert None not in item.difference_normalised
    assert strict_round_trip(result)["ranking"]


def test_score_overflow_is_an_error_not_a_nonfinite_score():
    subject, reference = synthetic_pair(gain=1e95)
    # a huge difference over an uncertainty that is only a tiny model floor
    subject = replace(
        subject,
        timing_sigma_s=0.0,
        scale=scale_with(mass_kg=1e-30, height_m=1e-30),
    )
    reference = replace(
        reference,
        timing_sigma_s=0.0,
        scale=scale_with(mass_kg=1e30, height_m=1e30),
        floors={"hands": (1e-100, 1e-100)},
    )
    with pytest.raises(ValueError, match="score"):
        compare(subject, reference, samples_per_phase=2)
