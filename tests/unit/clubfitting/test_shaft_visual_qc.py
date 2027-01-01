"""The Blender smoke must cover both signed channels, poses and event holds."""

import math

import pytest

from scripts.shaft_visual_qc import keyframes
from src.shared.python.clubfitting.shaft_visuals import freeze_timeline, shaft_geometry

pytestmark = pytest.mark.unit


def test_qc_uses_five_moving_matched_samples_with_both_signs() -> None:
    poses = keyframes()
    assert len(poses) == 5
    assert len({pose.grip_m for frame, pose in poses}) == 5
    frames = [frame for frame, pose in poses]
    assert freeze_timeline(frames, hold_frames=1) == (0, 1, 1, 2, 2, 3, 3, 4)
    samples = [shaft_geometry(frame, pose) for frame, pose in poses]
    for geom in samples:
        assert math.dist(geom.rigid_m[0], geom.rigid_m[-1]) == pytest.approx(1.143)
        assert {p.view for p in geom.ribbons} == {"FO", "DTL"}
    for view in ("FO", "DTL"):
        tones = {p.tone for geom in samples for p in geom.ribbons if p.view == view}
        assert tones == {"amber", "teal"}
