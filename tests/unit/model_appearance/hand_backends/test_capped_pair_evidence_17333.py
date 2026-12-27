"""The capped grip evidence shows the actual pair and measures the drawn grip."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import render_hand_backend_roll_evidence as roll
from src.shared.python.grip_spec import GripSpec
from src.shared.python.model_appearance.geometry import Mesh
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.posing import (
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.preview import (
    tapered_club_drawables,
)
from src.shared.python.model_appearance.hand_backends.qa import load_hand_visual_quality
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    default_settings,
)
from src.shared.python.model_appearance.hand_backends.skinned_pair import (
    build_grip_hands,
)
from src.shared.python.model_appearance.hand_backends.types import HandVisualResult
from src.shared.python.model_appearance.skinned_club_hands import (
    owner_grip_spec,
    seat_settings,
    trail_seat,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("legacy", [False, True], ids=["owner", "legacy"])
def test_capped_pair_frames_and_clearances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    """Only substitute the rasterizer. Compare every scene with the coupled solver."""
    scenes = []
    original = default_settings()

    def capture(drawables, **kwargs):
        scenes.append(drawables)
        return np.zeros((96, 96, 3), dtype=np.uint8)

    monkeypatch.setattr(roll, "render_shaded_scene_rgb", capture)
    mode = "legacy_capped_pair" if legacy else "capped_pair"
    option = "--legacy-capped-pair" if legacy else "--capped-pair"
    assert roll.main([option, "--output-dir", str(tmp_path)]) == 0
    assert default_settings() == original
    report = json.loads((tmp_path / f"{mode}.json").read_text())
    rolls = [0.0] if legacy else list(roll.ROLLS)
    assert len(scenes) == 4 * len(rolls)
    assert [row["roll_deg"] for row in report["poses"]] == rolls
    profile = load_golf_grip().to_tapered_profile()
    radius = 0.014 if legacy else load_hand_visual_quality()["grip_radius_m"]
    assert isinstance(radius, float)
    settings = replace(
        original if legacy else seat_settings(trail_seat()), grip_profile=profile
    )
    for i, row in enumerate(report["poses"]):
        spec = GripSpec.legacy() if legacy else owner_grip_spec(row["roll_deg"])
        assert row["below_butt_m"] == spec.lead_below_butt_m
        assert row["radius_m"] == radius
        assert all(frame["file"].startswith(f"{mode}_") for frame in row["frames"])
        pair = build_grip_hands(spec, grip_radius_m=radius, settings=settings)
        obstacle = tapered_grip_obstacle(profile, radius, spec.lead_below_butt_m)
        grip = tapered_club_drawables(profile, radius, spec.lead_below_butt_m)[0][0]
        for scene in scenes[4 * i : 4 * i + 4]:
            np.testing.assert_allclose(scene[2][0].vertices, grip.vertices)
            for j, side in enumerate(("lead", "trail")):
                vertices = pair[side].mesh.vertices
                np.testing.assert_allclose(scene[j][0].vertices, vertices)
                assert row["min_clearance_m"][side] == pytest.approx(
                    float(obstacle(vertices).min())
                )
        assert len(row["frames"]) == 2
        assert all((tmp_path / frame["file"]).is_file() for frame in row["frames"])


@pytest.mark.parametrize("fault", ["missing", "station", "radius", "profile", "sunk"])
def test_refuse_invalid_capped_pair(fault: str) -> None:
    profile = load_golf_grip().to_tapered_profile()
    mesh = Mesh(np.eye(3) * 0.05 + [0.04, 0, 0], np.array([[0, 1, 2]]))
    lead = HandVisualResult(
        "skinned_human",
        "lead",
        mesh,
        (0.8, 0.6, 0.5),
        0.011,
        grip_profile=profile,
        grip_below_butt_m=0.09,
    )
    trail = replace(lead, side="trail")
    obstacle = tapered_grip_obstacle(profile, 0.011, 0.09)
    expected_gap = float(obstacle(mesh.vertices).min())
    assert expected_gap > 0
    assert roll.capped_clearances({"lead": lead, "trail": trail}) == {
        "lead": expected_gap,
        "trail": expected_gap,
    }
    if fault == "missing":
        lead = replace(lead, grip_profile=None, grip_below_butt_m=None)
    elif fault == "station":
        trail = replace(trail, grip_below_butt_m=0.08)
    elif fault == "radius":
        trail = replace(trail, grip_radius_m=0.012)
    elif fault == "profile":
        trail = replace(trail, grip_profile=replace(profile, butt_cap_flare_m=0.0))
    else:
        trail = replace(trail, mesh=Mesh(np.eye(3) * 0.05, mesh.faces))
    with pytest.raises(
        ValueError, match="penetration" if fault == "sunk" else "shared capped grip"
    ):
        roll.capped_clearances({"lead": lead, "trail": trail})


@pytest.mark.parametrize("fault", ["radius", "station"])
def test_reject_pair_on_wrong_requested_grip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Both hands can agree with one another and still miss the requested grip."""
    spec = owner_grip_spec()
    radius = load_hand_visual_quality()["grip_radius_m"]
    assert isinstance(radius, float)
    lead = HandVisualResult(
        "skinned_human",
        "lead",
        Mesh(np.eye(3) * 0.05 + [0.04, 0, 0], np.array([[0, 1, 2]])),
        (0.8, 0.6, 0.5),
        radius + 0.001 if fault == "radius" else radius,
        grip_profile=load_golf_grip().to_tapered_profile(),
        grip_below_butt_m=spec.lead_below_butt_m + (0.01 if fault == "station" else 0),
    )
    pair = {"lead": lead, "trail": replace(lead, side="trail")}
    monkeypatch.setattr(roll, "build_grip_hands", lambda *args, **kwargs: pair)
    monkeypatch.setattr(roll, "_render_strip_and_iso", lambda *args: [])
    with pytest.raises(ValueError, match="requested grip"):
        roll.render_capped_pair(tmp_path)
    assert not list(tmp_path.iterdir())
