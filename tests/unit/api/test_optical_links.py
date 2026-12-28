"""Keep the offline viewer in sync with the motion matching skeleton."""

import json
from pathlib import Path

import pytest

from src.shared.python.motion_matching.body_skeleton import default_body_segments
from src.shared.python.motion_matching.loaders.c3d_body import (
    canonical_body_marker_names,
)


@pytest.mark.unit
def test_offline_links_follow_the_canonical_body() -> None:
    """The JSON is a browser snapshot of the canonical marker graph."""
    names = canonical_body_marker_names()
    links = default_body_segments(names)
    asset = Path(__file__).resolve().parents[3] / "ui/src/components/markers/body.json"
    assert json.loads(asset.read_text(encoding="utf-8")) == [
        [link.a, link.b, link.group] for link in links
    ]
