"""Analytic two-swing comparison checks. Synthetic data only."""

import json
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.momentum.core import synthetic_fixture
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


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (True, TypeError),
        (np.True_, TypeError),
        ("1", TypeError),
        (None, TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (-1.0, ValueError),
    ],
)
def test_public_numbers_reject_bad_values(bad, error):
    subject, reference = synthetic_pair()
    events = dict(subject.events)
    calls = (
        lambda: BodyScale(bad, 1.8, False),
        lambda: BodyScale(80.0, bad, False),
        lambda: replace(subject, timing_sigma_s=bad),
        lambda: replace(subject, floors={"hands": (bad, 0.0)}),
        lambda: replace(subject, floors={"hands": (0.0, bad)}),
        lambda: synthetic_pair(gain=bad),
        lambda: synthetic_pair(stretch=bad),
    )
    for call in calls:
        with pytest.raises(error):
            call()
    # a sample count must be an integer, so every bad float is a wrong type
    with pytest.raises(TypeError):
        compare(subject, reference, samples_per_phase=bad)
    if bad != -1.0:  # a negative time is legal when the events still increase
        with pytest.raises(error):
            replace(subject, events={**events, "address": bad})


def test_public_numbers_ranges_and_numpy_scalars():
    subject, reference = synthetic_pair()
    for call in (
        lambda: BodyScale(80.0, 0.0, False),
        lambda: compare(subject, reference, samples_per_phase=0),
        lambda: compare(subject, reference, samples_per_phase=-1),
        lambda: synthetic_pair(gain=0.0),
        lambda: replace(subject, floors={"hands": (1.0,)}),
    ):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(TypeError):
        compare(subject, reference, samples_per_phase=2.0)
    BodyScale(np.float32(80.0), np.int64(2), False)
    replace(subject, timing_sigma_s=0, floors={"hands": (0, np.float64(1.0))})
    compare(subject, reference, samples_per_phase=np.int64(2))
