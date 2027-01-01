"""Showcase golfers are dressed on the slim body profile (#18318)."""

from __future__ import annotations

import json

import pytest

from scripts.showcase_frames import dressing

pytestmark = pytest.mark.unit


def test_showcase_spec_names_the_slim_profile_and_keeps_the_rest() -> None:
    spec = json.dumps({"subject": {"stature_m": 1.7}, "club": 1})
    got = json.loads(dressing.showcase_spec(spec))
    assert got == {
        "subject": {"stature_m": 1.7, "body_skin_profile": "showpiece"},
        "club": 1,
    }


def test_a_profile_already_chosen_is_kept() -> None:
    spec = json.dumps({"subject": {"body_skin_profile": "showpiece"}})
    assert json.loads(dressing.showcase_spec(spec)) == json.loads(spec)


def test_an_unknown_profile_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown fit profile"):
        dressing.showcase_spec("{}", "nope")


def test_a_spec_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(ValueError, match="JSON object"):
        dressing.showcase_spec("[]")
