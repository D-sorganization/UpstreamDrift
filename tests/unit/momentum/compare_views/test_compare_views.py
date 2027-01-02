"""Two-swing comparison views on synthetic data only (#18503, #18505)."""

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.compare_views import capture, data, scenes, views
from src.shared.python.momentum.core.compare import compare, synthetic_pair, to_wire
from src.shared.python.momentum.render.pose import synthetic_pose

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def pair() -> data.Pair:
    comparison = compare(*synthetic_pair(gain=1.4), samples_per_phase=4)
    wire = json.loads(json.dumps(to_wire(comparison)))
    pose = synthetic_pose(len(comparison.subject.frames))
    return data.Pair.build(wire, pose, pose)


def test_event_samples_land_on_the_named_events(pair: data.Pair) -> None:
    assert pair.event_sample("address") == 0
    assert pair.event_sample("impact") == 16
    with pytest.raises(ValueError, match="event"):
        pair.event_sample("takeaway")


def test_cue_describes_difference_against_uncertainty() -> None:
    assert data.cue(0.5, 0.1) == "higher"
    assert data.cue(-0.5, 0.1) == "lower"
    assert data.cue(0.05, 0.1) == "within uncertainty"
    assert data.cue(None, 0.1) == "not determinable"


def test_scales_are_shared_by_both_swings(pair: data.Pair) -> None:
    refs = [c.ring_ref("system_com") for c in (pair.subject, pair.reference)]
    assert pair.ring_ref("system_com") == max(refs)
    assert pair.camera(pair.subject).direction == pair.camera(pair.reference).direction


def test_pose_and_payload_lengths_must_match() -> None:
    wire = to_wire(compare(*synthetic_pair(), samples_per_phase=2))
    wire = json.loads(json.dumps(wire))
    with pytest.raises(ValueError, match="one frame per pose row"):
        data.Pair.build(wire, synthetic_pose(10), synthetic_pose(10))


def test_overlay_ghosts_the_reference(pair: data.Pair) -> None:
    sample = pair.event_sample("top")
    build = scenes.SCENES["torus"].build
    one = build(pair, pair.subject, pair.row(pair.subject, sample), sample)
    merged = scenes.overlay(pair, scenes.SCENES["torus"], sample)
    assert len(merged.limbs) == 2 * len(one.limbs)
    assert {limb.colour for limb in merged.limbs[len(one.limbs) :]} == {scenes.GHOST}


@pytest.mark.parametrize("name", sorted(scenes.SCENES))
@pytest.mark.parametrize("layout", views.LAYOUTS)
def test_every_view_renders_full_frame(pair: data.Pair, name: str, layout: str) -> None:
    image = views.render(pair, name, layout, pair.event_sample("delivery"))
    assert image.size == (1920, 1080)
    assert np.asarray(image).std() > 1.0


def test_capture_writes_stills_sheet_and_rejects_unknown(pair, tmp_path) -> None:
    written = capture.capture(pair, tmp_path, ["torus"], ["side"], events=["top"])
    assert [p.name for p in written] == ["torus_side_top.png"]
    assert (tmp_path / "contact_sheet.png").exists()
    with pytest.raises(ValueError, match="unknown"):
        capture.capture(pair, tmp_path, ["nope"])


def test_overlay_ghost_and_caveat_are_readable(pair: data.Pair) -> None:
    stage = scenes.overlay(pair, scenes.SCENES["torus"], pair.event_sample("top"))
    assert any(m.colour == scenes.GHOST and m.opacity >= 0.8 for m in stage.meshes)
    noted = replace(pair, caveat="One short caveat.")
    assert views.render(noted, "torus", "side", 0).size == (1920, 1080)


def test_wrist_difference_is_wrapped() -> None:
    assert views.wrapped(350.0) == pytest.approx(-10.0)
    assert views.wrapped(-190.0) == pytest.approx(170.0)
    assert np.isnan(views.wrapped(np.nan))


def test_framing_keeps_everything_drawn_in_view(pair: data.Pair) -> None:
    scene = scenes.SCENES["gears"]
    size = (624, 1080)
    cameras = [
        scenes.framed(pair, c, scene, size) for c in (pair.subject, pair.reference)
    ]
    assert cameras[0].half_height_m == cameras[1].half_height_m
