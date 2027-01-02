"""Two-swing comparison views on synthetic data only (#18503, #18505)."""

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.compare_views import capture, data, scenes, views
from src.shared.python.momentum.core.compare import compare, synthetic_pair, to_wire
from src.shared.python.momentum.render.context import Context
from src.shared.python.momentum.render.pose import PoseTrack, synthetic_pose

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
    refs = [c.payload.h_ref["system_com"] for c in (pair.subject, pair.reference)]
    assert pair.h_ref("system_com") == max(refs)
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


def test_context_answers_for_its_source_and_view_direction(pair: data.Pair) -> None:
    assert pair.subject.synthetic is True
    assert pair.reference.view_direction == pair.camera(pair.subject).direction


def test_torus_rings_use_the_same_mode_as_the_cues(
    pair: data.Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    modes: list[str] = []

    def spy(angular, *args, **kwargs):
        modes.append(angular.reference_mode)
        return []

    monkeypatch.setattr(scenes.glyphs, "torus_glyph", spy)
    scenes.SCENES["torus"].build(pair, pair.subject, 0, 0)
    assert set(modes) == {"system_com"}


@pytest.mark.parametrize(
    ("subject", "reference", "note"),
    [
        (True, True, "Synthetic data"),
        (False, False, "Model-derived, estimated"),
        (True, False, "Synthetic data: subject. Reference: model-derived, estimated"),
        (False, True, "Synthetic data: reference. Subject: model-derived, estimated"),
    ],
)
@pytest.mark.parametrize("layout", views.LAYOUTS)
def test_source_note_identifies_each_synthetic_swing(
    pair: data.Pair, subject: bool, reference: bool, note: str, layout: str
) -> None:
    def flagged(context, synthetic):
        return replace(
            context,
            payload=replace(context.payload, synthetic=synthetic),
            pose=replace(context.pose, synthetic=synthetic),
        )

    mixed = replace(
        pair,
        subject=flagged(pair.subject, subject),
        reference=flagged(pair.reference, reference),
    )
    assert views._notes(mixed, layout, "wrists")[-1] == note


def _steering(pair: data.Pair, subject: float, reference: float) -> data.Pair:
    rows = len(pair.subject.steer_deg)
    return replace(
        pair,
        subject=replace(pair.subject, steer_deg=np.full(rows, subject)),
        reference=replace(pair.reference, steer_deg=np.full(rows, reference)),
    )


@pytest.mark.parametrize(
    ("subject", "reference", "text"),
    [
        (170.0, -170.0, "-20 deg"),
        (-170.0, 170.0, "+20 deg"),
        (np.nan, 10.0, "not determinable"),
    ],
)
def test_steer_difference_is_the_shortest_signed_angle(
    pair: data.Pair, subject: float, reference: float, text: str
) -> None:
    legend = views._legend(_steering(pair, subject, reference), "wrists", 0)
    assert legend[0][0] == f"Wrist Wheel Steer: {text}"


@pytest.mark.parametrize("panel", ["shoulders", "hips", "wrists"])
def test_angle_panels_plot_the_difference_used_by_the_cues(
    pair: data.Pair, panel: str
) -> None:
    shifted = _steering(pair, 170.0, -170.0)
    axes = views._figure(shifted, panel, 0).axes
    differences = [a for a in axes if "Difference" in a.get_title()]
    assert len(differences) == 2
    for axis, (_, _, _, delta, _) in zip(
        differences, views._angle_lines(shifted, panel), strict=True
    ):
        np.testing.assert_allclose(axis.lines[0].get_ydata(), delta)
    if panel == "wrists":
        np.testing.assert_allclose(differences[0].lines[0].get_ydata(), -20.0)


def _turned_at_row_zero(angle_deg: float) -> PoseTrack:
    """Synthetic pose whose pre-address row 0 holds a different posture."""
    pose = synthetic_pose(121)
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    segments = {name: track.copy() for name, track in pose.segments.items()}
    for track in segments.values():
        track[0] = track[0] @ turn.T
    assert pose.grip_rotation is not None
    rotations = pose.grip_rotation.copy()
    rotations[0] = turn @ rotations[0]
    return replace(pose, segments=segments, grip_rotation=rotations)


@pytest.mark.parametrize("panel", ["shoulders", "hips", "wrists"])
def test_angles_and_camera_are_zeroed_at_address_not_row_zero(panel: str) -> None:
    comparison = compare(*synthetic_pair(gain=1.0), samples_per_phase=4)
    wire = json.loads(json.dumps(to_wire(comparison)))
    built = data.Pair.build(wire, synthetic_pose(121), _turned_at_row_zero(60.0))
    assert built.reference_rows[0] > 0
    for label, _, _, delta, _ in views._angle_lines(built, panel):
        np.testing.assert_allclose(delta, 0.0, atol=1e-9, err_msg=label)
    assert built.subject.camera == built.reference.camera


def test_context_rejects_an_address_row_outside_the_pose() -> None:
    with pytest.raises(ValueError, match="address"):
        Context.build(synthetic_pose(121), address=121)


def _reversed_groups(context: Context, rows: range) -> Context:
    frames = list(context.payload.frames)
    for row in rows:
        groups = dict(reversed(list(frames[row].groups.items())))
        frames[row] = replace(frames[row], groups=groups)
    return replace(context, payload=replace(context.payload, frames=tuple(frames)))


def _drawn(stage) -> list[tuple]:
    return sorted(
        (str(mesh.colour), np.round(mesh.data.points, 6).tobytes())
        for mesh in stage.meshes
    )


@pytest.mark.parametrize("name", ["gears", "tornado"])
@pytest.mark.parametrize("every_frame", [True, False])
def test_stack_levels_follow_the_shared_group_order(
    pair: data.Pair, name: str, every_frame: bool
) -> None:
    sample = pair.event_sample("top")
    row = pair.row(pair.reference, sample)
    rows = range(len(pair.reference.payload.frames)) if every_frame else [row]
    swapped = replace(pair, reference=_reversed_groups(pair.reference, rows))
    build = scenes.SCENES[name].build
    expected = build(pair, pair.reference, row, sample)
    actual = build(swapped, swapped.reference, row, sample)
    assert _drawn(actual) == _drawn(expected)
