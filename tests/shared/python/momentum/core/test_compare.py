"""Analytic two-swing comparison checks. Synthetic data only."""

import json
from dataclasses import replace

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
