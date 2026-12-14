"""#14727: the face angle a still renders, stated per event sample.

The SHOW stills are accepted evidence for a reference whose face was the whole
subject of #14727, yet nothing in the same-input API could name the face at an
arbitrary event sample. :func:`face_baseline_disclosure` reports address and
impact by *time*; the stills receipt works from *frame indices* (the v1
face-centre rules, ``event_frames``), so the per-sample reading needs its own
entry point. It is the same fail-closed discipline as the disclosure: a frame
the capture did not observe reports ``None`` rather than a borrowed or zeroed
angle.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching.same_input.reference import (
    face_at_event_samples,
    face_baseline_disclosure,
)

pytestmark = pytest.mark.unit


def test_each_named_event_reports_its_own_face_angle() -> None:
    face = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    times = np.arange(5, dtype=float)

    record = face_at_event_samples(face, times, {"address": 0, "impact": 3})

    assert record == {"address": 1.0, "impact": 4.0}


@pytest.mark.parametrize("unobserved", [np.nan, np.inf, -np.inf])
def test_an_unobserved_sample_reports_none_instead_of_an_angle(unobserved) -> None:
    """NaN is the capture's marker for an unobserved face (#14727); the same
    fail-closed rule covers a non-finite reading."""
    face = np.array([1.0, unobserved, 3.0])
    times = np.arange(3, dtype=float)

    assert face_at_event_samples(face, times, {"top": 1}) == {"top": None}


def test_an_event_outside_the_recorded_samples_reports_none() -> None:
    """A still past the horizon has no face; the nearest sample is not it."""
    face = np.array([1.0, 2.0, 3.0])
    times = np.arange(3, dtype=float)

    assert face_at_event_samples(face, times, {"follow_through": 9}) == {
        "follow_through": None
    }


def test_angles_fold_exactly_as_the_disclosure_reports_them() -> None:
    """One fold for both records, so an event angle and a disclosure angle for
    the same sample cannot disagree by 360 deg."""
    face = np.array([190.0, -181.0, 180.0, -180.0])
    times = np.arange(4, dtype=float)

    record = face_at_event_samples(face, times, {"a": 0, "b": 1, "c": 2, "d": 3})
    disclosed = face_baseline_disclosure(face, times)

    assert record == pytest.approx({"a": -170.0, "b": 179.0, "c": -180.0, "d": -180.0})
    assert all(
        -180.0 <= angle < 180.0 for angle in record.values() if angle is not None
    )
    assert disclosed["address_deg"] == pytest.approx(record["a"])


@pytest.mark.parametrize(
    "face, times, events",
    [
        # A negative index would silently read from the end of the series.
        (np.array([1.0, 2.0, 3.0]), np.arange(3.0), {"address": -1}),
        # An event frame has to be a sample number, not a label or a float.
        (np.array([1.0, 2.0, 3.0]), np.arange(3.0), {"address": 1.5}),  # type: ignore[dict-item]
        (np.array([1.0, 2.0, 3.0]), np.arange(4.0), {"address": 0}),
        (np.array([[1.0], [2.0], [3.0]]), np.arange(3.0), {"address": 0}),
        (np.array(["1.0", "2.0", "3.0"]), np.arange(3.0), {"address": 0}),
    ],
)
def test_it_refuses_an_event_it_cannot_place(face, times, events) -> None:
    with pytest.raises(ValueError):
        face_at_event_samples(face, times, events)
