"""Synthetic archive contracts for the shoulder review renderer (#18494, #18572)."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from scripts.render_shoulder_review import (
    JOINT_BODIES,
    TOUR_REFERENCE_CLUB,
    TOUR_REFERENCE_METRIC,
    ShoulderTrack,
    _build_sheet,
    _event_line_labels,
    _load_plotting,
    _select_rows,
    _sheet_layout,
    _sheet_specs,
    check_shoulder_openness,
    load_track,
    render_review,
    shoulder_openness_at_impact,
)
from src.shared.python.momentum.overlays import shoulder_board, shoulder_series
from src.tools.swing_report_package.metric_flags import Status

pytestmark = pytest.mark.unit


def archive(path, **overrides):
    pose = {
        "l_thigh": [0, 0.2, 0.9],
        "r_thigh": [0, -0.2, 0.9],
        "l_shank": [0, 0.2, 0.5],
        "r_shank": [0, -0.2, 0.5],
        "l_upper_arm": [0, 0.2, 1.4],
        "r_upper_arm": [0, -0.2, 1.4],
        "l_elbow_forearm": [0, 0.2, 1.1],
        "r_elbow_forearm": [0, -0.2, 1.1],
        "hands_grip": [0, 0.2, 0.8],
        "r_wrist_link": [0, -0.2, 0.8],
        # Decoy twist origins must never become the wrist centres.
        "l_forearm": [0, 0.1, 1.0],
        "r_forearm": [0, -0.1, 1.0],
    }
    names = list(pose)
    points = np.tile(np.array(list(pose.values())), (4, 1, 1))
    values = {
        "t": np.arange(4) / 10,
        "joint_child": names,
        "joint_pos": points,
        "ev_names": ["address", "top", "impact"],
        "ev_frames": [0, 1, 3],
    }
    values.update(overrides)
    np.savez(path, **cast("dict[str, Any]", values))


def test_anatomical_mapping_and_optional_connectors(tmp_path):
    path = tmp_path / "synthetic.npz"
    archive(path)
    track = load_track(path)
    assert track.joints["left_elbows"][0, 2] == 1.1
    assert track.joints["left_wrists"][0, 2] == 0.8
    assert track.joints["right_wrists"][0, 1] == -0.2
    assert track.events == {"address": 0, "top": 1, "impact": 3}
    assert track.turn_deg == pytest.approx(np.zeros(4))


@pytest.mark.parametrize(
    "overrides",
    [
        {"t": [0, 0, 0.2, 0.3]},
        {"joint_pos": np.full((4, 12, 3), np.nan)},
        {"joint_child": ["pelvis"]},
        {"ev_frames": [0, 1, 8]},
        {"ev_frames": [0, np.nan, 3]},
        {"ev_names": ["address", "top", "top"]},
    ],
)
def test_invalid_archive_fails_before_render(tmp_path, overrides):
    path = tmp_path / "invalid.npz"
    archive(path, **overrides)
    with pytest.raises(ValueError):
        load_track(path)


def test_missing_archive_key_raises_value_error(tmp_path):
    path = tmp_path / "missing.npz"
    np.savez(path, t=[0.0, 0.1])
    with pytest.raises(ValueError, match="missing archive key"):
        load_track(path)


def test_down_the_line_camera_is_behind_on_trail_side():
    # Anatomical left toward -Y, hands toward -X (spec frame: golfer faces
    # -X, target -Y), so layout azimuth is 180 and down-the-line, seen from
    # behind on the trail (+Y) side, must be azimuth - 90 = 90, not +90.
    joints = {key: np.zeros((2, 3)) for key in JOINT_BODIES}
    joints["left_hips"][:] = [0, -0.2, 0.9]
    joints["right_hips"][:] = [0, 0.2, 0.9]
    joints["left_wrists"][:] = [-0.5, -0.2, 0.9]
    joints["right_wrists"][:] = [-0.5, 0.2, 0.9]
    track = ShoulderTrack(
        np.array([0.0, 0.1]),
        joints,
        {"address": 0, "impact": 1},
        np.zeros(2),
        np.zeros(2),
    )
    layout = _sheet_layout(track, {"address": 0, "impact": 1})
    specs = {
        spec.camera: spec.azim
        for spec in _sheet_specs(layout, Path("out"), (), "Synthetic", "Synthetic")
    }
    assert layout.azimuth == pytest.approx(180.0)
    assert specs["face_on"] == pytest.approx(180.0)
    assert specs["down_the_line"] == pytest.approx(90.0)


def test_fractional_exporter_events_select_nearest_sample(tmp_path):
    path = tmp_path / "fractional.npz"
    archive(path, ev_frames=[0, 1.6, 3])
    assert load_track(path).events["top"] == 2


def test_headless_review_emits_stamped_images_and_toggle(tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image

    path = tmp_path / "synthetic.npz"
    archive(path)
    outputs = render_review(
        load_track(path),
        tmp_path / "review",
        "Synthetic",
        connectors=("shoulders",),
        provenance="Synthetic",
    )
    assert len(outputs) == 2
    for image in outputs:
        with Image.open(image) as result:
            assert result.size == (2400, 1400)
            assert result.info["Description"].startswith("PROVISIONAL INERTIA")
    with pytest.raises(ValueError, match="unknown connector"):
        render_review(load_track(path), tmp_path, "Synthetic", connectors=("ankles",))


def _rot_z(deg: float) -> np.ndarray:
    radians = np.radians(deg)
    cos, sin = np.cos(radians), np.sin(radians)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def _spec_frame_pose(shoulder_turn: float, hip_turn: float, tilt: float = 0.0):
    """Golfer faces -X, target -Y, anatomical left toward -Y, Z up."""
    hip_centre, shoulder_centre = (
        np.array([0.0, 0.0, 0.95]),
        np.array([0.05, 0.0, 1.45]),
    )
    pose = {
        "hands_grip": np.array([-0.20, -0.05, 1.0]),
        "r_wrist_link": np.array([-0.20, 0.05, 1.0]),
    }
    for side, sign in (("left", -1.0), ("right", 1.0)):
        prefix = "l_" if side == "left" else "r_"
        lift = -sign * 0.2 * np.sin(np.radians(tilt))
        pose[f"{prefix}thigh"] = hip_centre + _rot_z(hip_turn) @ [0.0, sign * 0.10, 0.0]
        pose[f"{prefix}shank"] = np.array([0.0, sign * 0.12, 0.5])
        shifted = shoulder_centre + _rot_z(shoulder_turn) @ [0.0, sign * 0.20, 0.0]
        pose[f"{prefix}upper_arm"] = shifted + [0.0, 0.0, lift]
        arm = np.array([0.15, sign * 0.18, -0.25])
        pose[f"{prefix}elbow_forearm"] = shoulder_centre + _rot_z(shoulder_turn) @ arm
    return pose


def turned_archive(path):
    """Five-frame swing: address, top, delivery, impact and finish in world metres."""
    turns = [
        (0.0, 0.0, 0.0),
        (-95.0, -45.0, 20.0),
        (-20.0, 8.0, 18.0),
        (6.0, 35.0, 22.0),
    ]
    bodies = [_spec_frame_pose(*turn) for turn in [*turns, (70.0, 80.0, 10.0)]]
    names = list(bodies[0])
    np.savez(
        path,
        t=np.array([0.0, 0.7, 1.0, 1.12, 1.5]),
        joint_child=names,
        joint_pos=np.array([[body[name] for name in names] for body in bodies]),
        ev_names=["address", "top", "delivery", "impact"],
        ev_frames=[0, 1, 2, 3],
    )


def _sheet_figure(path, camera: str = "face_on"):
    track = load_track(path)
    layout = _sheet_layout(track, _select_rows(track))
    plotting = _load_plotting()
    specs = _sheet_specs(layout, path.parent, (), "Synthetic", "Synthetic")
    spec = next(item for item in specs if item.camera == camera)
    with plotting.module.rc_context():
        plotting.style.use("dark_background")
        figure = _build_sheet(track, layout, spec, plotting)
        figure.canvas.draw()
    return track, layout, figure


def _projected_body(ax, track: ShoulderTrack, row: int) -> np.ndarray:
    from mpl_toolkits.mplot3d import proj3d

    board = shoulder_board(
        track.joints["left_shoulders"][row],
        track.joints["right_shoulders"][row],
        (track.joints["left_hips"][row] + track.joints["right_hips"][row]) / 2,
    )
    points = np.array(
        [value[row] for value in track.joints.values()] + list(board.outline)
    )
    xs, ys, _ = proj3d.proj_transform(
        points[:, 0], points[:, 1], points[:, 2], ax.get_proj()
    )
    return ax.transData.transform(np.column_stack([xs, ys]))


def test_trace_panel_labels_every_event_line_in_the_row_gap(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "turned.npz"
    turned_archive(path)
    track, layout, figure = _sheet_figure(path)
    renderer = figure.canvas.get_renderer()
    trace = next(ax for ax in figure.axes if ax.name != "3d")
    trace_top = trace.get_window_extent(renderer).y1
    panels_bottom = min(
        ax.get_window_extent(renderer).y0 for ax in figure.axes if ax.name == "3d"
    )
    for name, row in layout.rows.items():
        matches = [text for text in trace.texts if text.get_text() == name.title()]
        assert len(matches) == 1, name
        assert matches[0].xy[0] == pytest.approx(track.time_s[row])
        box = matches[0].get_window_extent(renderer)
        assert box.y0 >= trace_top
        assert box.y1 <= panels_bottom
    coincident = {"address": 0, "top": 1, "delivery": 1, "impact": 3}
    assert _event_line_labels(coincident) == [
        (0, "Address"),
        (1, "Top / Delivery"),
        (3, "Impact"),
    ]


def test_time_axis_label_and_footer_lines_are_spaced_apart(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "turned.npz"
    turned_archive(path)
    _, _, figure = _sheet_figure(path)
    renderer = figure.canvas.get_renderer()
    trace = next(ax for ax in figure.axes if ax.name != "3d")
    xlabel = trace.xaxis.label.get_window_extent(renderer)
    by_gid = {text.get_gid(): text for text in figure.texts}
    provenance = by_gid["provenance-footer"].get_window_extent(renderer)
    caveat = by_gid["caveat-footer"].get_window_extent(renderer)
    assert xlabel.y0 - provenance.y1 >= 16
    assert provenance.y0 - caveat.y1 >= 16


def test_header_lines_stay_separated(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "simple.npz"
    archive(path)
    _, _, figure = _sheet_figure(path)
    renderer = figure.canvas.get_renderer()
    by_gid = {text.get_gid(): text for text in figure.texts}
    title = by_gid["title"].get_window_extent(renderer)
    stamp = by_gid["stamp"].get_window_extent(renderer)
    connectors = by_gid["connectors"].get_window_extent(renderer)
    assert title.y0 - stamp.y1 >= 8
    assert stamp.y0 - connectors.y1 >= 8
    for ax in (ax for ax in figure.axes if ax.name == "3d"):
        assert connectors.y0 - ax.title.get_window_extent(renderer).y1 >= 8


@pytest.mark.parametrize("camera", ["face_on", "down_the_line"])
def test_event_panels_are_larger_and_never_clipped(tmp_path, camera):
    pytest.importorskip("matplotlib")
    path = tmp_path / "turned.npz"
    turned_archive(path)
    track, layout, figure = _sheet_figure(path, camera)
    renderer = figure.canvas.get_renderer()
    figure_height = figure.canvas.get_width_height()[1]
    panels = [ax for ax in figure.axes if ax.name == "3d"]
    assert [ax.get_title() for ax in panels] == ["Address", "Top", "Delivery", "Impact"]
    for ax in panels:
        row = layout.rows[ax.get_title().lower()]
        points = _projected_body(ax, track, row)
        box = ax.get_window_extent(renderer)
        assert points[:, 0].min() >= box.x0 and points[:, 0].max() <= box.x1
        assert points[:, 1].min() >= box.y0 and points[:, 1].max() <= box.y1
        extent = points[:, 1].max() - points[:, 1].min()
        assert extent / figure_height >= 0.32


def _openness_track(
    shoulder_deg: float, hip_deg: float, events: dict[str, int] | None = None
) -> ShoulderTrack:
    def pair(deg: float, z: float, half: float) -> tuple[np.ndarray, np.ndarray]:
        centre = np.array([0.05, 0.0, z])
        offset = _rot_z(deg) @ [0.0, half, 0.0]
        return centre - offset, centre + offset

    sh0, sh1 = pair(0.0, 1.4, 0.2), pair(shoulder_deg, 1.4, 0.2)
    hip0, hip1 = pair(0.0, 0.9, 0.1), pair(hip_deg, 0.9, 0.1)
    joints = {key: np.zeros((2, 3)) for key in JOINT_BODIES}
    joints.update(
        left_shoulders=np.array([sh0[0], sh1[0]]),
        right_shoulders=np.array([sh0[1], sh1[1]]),
        left_hips=np.array([hip0[0], hip1[0]]),
        right_hips=np.array([hip0[1], hip1[1]]),
    )
    series = shoulder_series(joints["left_shoulders"], joints["right_shoulders"])
    events = events or {"address": 0, "impact": 1}
    return ShoulderTrack(
        np.array([0.0, 1.0]), joints, events, series.turn_deg, series.tilt_deg
    )


def test_shoulder_openness_at_impact_reads_shoulder_and_hip_lines():
    openness = shoulder_openness_at_impact(_openness_track(8.0, 41.0))
    assert openness.shoulder_deg == pytest.approx(8.0)
    assert openness.hip_deg == pytest.approx(41.0)
    assert openness.separation_deg == pytest.approx(33.0)
    with pytest.raises(ValueError, match="impact"):
        shoulder_openness_at_impact(_openness_track(8.0, 41.0, {"address": 0}))


def test_openness_check_compares_separation_with_cited_meister_range():
    assert (TOUR_REFERENCE_METRIC, TOUR_REFERENCE_CLUB) == ("x_factor_impact", "5-iron")
    within = check_shoulder_openness(_openness_track(6.0, 39.0))
    assert within.finding.status is Status.WITHIN
    assert within.finding.metric == "x_factor_impact"
    assert "Meister" in within.finding.source
    assert within.finding.sample == "10 golfers"
    square = check_shoulder_openness(_openness_track(0.0, 0.0))
    assert square.finding.status is Status.OUTSIDE
    assert square.openness.separation_deg == pytest.approx(0.0)
    driver = check_shoulder_openness(_openness_track(6.0, 39.0), "driver")
    assert driver.finding.status is Status.NO_REFERENCE
