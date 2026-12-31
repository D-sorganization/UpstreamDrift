"""Source adapters into one swing capture (#17824), synthetic only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.reporting.swing_report.capture import (
    FittedShaft,
    SwingCapture,
    SwingContext,
    capture_from_keypoints,
    capture_from_markers,
    load_capture,
)
from src.shared.python.club_fitting.bend_trace import BendTrace
from src.shared.python.motion_pipeline.sources.rw3_adapter import (
    UnverifiedRW3SchemaError,
)
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_context, _capture = syn.make_context, syn.make_capture
LIMIT_RAD, SHAFT = syn.LIMIT_RAD, syn.SHAFT


def _assert_same_rotations(found: SwingCapture, swing: syn.SyntheticSwing) -> None:
    assert set(found.rotations) == set(swing.rotations)
    for name, expected in swing.rotations.items():
        np.testing.assert_allclose(found.rotations[name], expected, atol=1e-4)


def test_marker_and_video_sources_recover_the_segment_rotations() -> None:
    swing = syn.make_swing()
    names = list(swing.rotations)
    markers = capture_from_markers(
        syn.marker_trajectory(swing), syn.landmark_map(names), _context()
    )
    video = capture_from_keypoints(
        syn.keypoint_sequence(swing),
        syn.landmark_map(names, up_axis="+Z"),
        _context(rotation_residual_rad=1e-7),
    )
    assert (markers.provenance, video.provenance) == ("measured", "fitted")
    for capture in (markers, video):
        _assert_same_rotations(capture, swing)
        np.testing.assert_allclose(capture.clubhead_m, swing.clubhead_m, atol=1e-12)


def test_load_capture_keeps_the_rw3_fence(tmp_path: Path) -> None:
    fenced = tmp_path / "swing.rw3"
    fenced.write_bytes(b"synthetic")
    with pytest.raises(UnverifiedRW3SchemaError):
        load_capture(fenced, syn.landmark_map(["club"]), _context())


def test_load_capture_reads_a_synthetic_c3d_file(tmp_path: Path) -> None:
    ezc3d = pytest.importorskip("ezc3d")
    swing = syn.make_swing()
    trajectory = syn.marker_trajectory(swing)
    names = trajectory.marker_names
    points = np.ones((4, len(names), trajectory.num_frames))
    for index, frame in enumerate(trajectory.frames):
        points[:3, :, index] = np.transpose(
            [(m.x * 1e3, m.y * 1e3, m.z * 1e3) for m in frame.markers.values()]
        )
    c3d = ezc3d.c3d()
    c3d["parameters"]["POINT"]["RATE"]["value"] = [1 / syn.DT]
    c3d["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    c3d["parameters"]["POINT"]["LABELS"]["value"] = names
    c3d["data"]["points"] = points
    path = tmp_path / "swing.c3d"
    c3d.write(str(path))

    # A C3D clock starts at zero, so the declared events move with it.
    start = syn.TIMES[0]
    context = _context(
        address_s=syn.ADDRESS_S - start,
        impact_s=syn.IMPACT_S - start,
        finish_s=syn.FINISH_S - start,
        plane_window_s=(1.4 - start, 1.6 - start),
    )
    landmarks = syn.landmark_map(list(swing.rotations), up_axis="+Y")
    capture = load_capture(path, landmarks, context)
    assert capture.provenance == "measured"
    np.testing.assert_allclose(capture.clubhead_m, swing.clubhead_m, atol=1e-6)
    _assert_same_rotations(capture, swing)


def test_mujoco_fit_replays_into_the_same_rotations() -> None:
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.swing_capture import (
        capture_from_mujoco,
    )

    swing = syn.make_swing()
    mount = Rotation.from_euler("XYZ", [0.3, -0.5, 0.9])
    names = list(swing.rotations)
    bodies = "".join(
        f'<body name="b_{n}" pos="0 0 1"><joint type="ball"/><geom size="0.01"/>'
        + (f'<site name="head" pos="{head}"/>' if n == "club" else "")
        + "</body>"
        for n in names
        for head in [
            " ".join(map(str, mount.inv().apply([0.0, -syn.CLUB_LENGTH_M, 0.0])))
        ]
    )
    model = mujoco.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody></mujoco>"
    )
    # Body frame = segment frame @ mount, so the calibration is mount inverse.
    qpos = np.column_stack(
        [
            (Rotation.from_matrix(swing.rotations[n]) * mount).as_quat()[
                :, [3, 0, 1, 2]
            ]
            for n in names
        ]
    )
    head = mount.as_matrix() @ mount.inv().apply([0.0, -syn.CLUB_LENGTH_M, 0.0])
    np.testing.assert_allclose(head, [0.0, -syn.CLUB_LENGTH_M, 0.0], atol=1e-12)
    capture = capture_from_mujoco(
        model,
        syn.TIMES,
        qpos,
        bodies={n: (f"b_{n}", mount.inv().as_matrix()) for n in names},
        clubhead_site="head",
        lines={"club": ["b_club"]},
        context=_context(rotation_residual_rad=1e-7, shaft=SHAFT),
    )
    np.testing.assert_allclose(capture.clubhead_m, swing.clubhead_m, atol=1e-9)
    assert (capture.provenance, capture.context.shaft) == ("fitted", SHAFT)
    # Declared bodies in order; the club line ends at the clubhead.
    assert capture.lines_m["club"].shape == (len(syn.TIMES), 2, 3)
    np.testing.assert_allclose(
        capture.lines_m["club"][:, -1], swing.clubhead_m, atol=1e-9
    )
    np.testing.assert_allclose(capture.lines_m["club"][:, 0], [[0, 0, 1]] * 376)
    _assert_same_rotations(capture, swing)


def test_shaft_estimate_reads_the_bend_trace_at_impact() -> None:
    trace = BendTrace(
        np.array([-0.1, 0.0]), np.array([-30.0, 12.0]), np.array([3.0, -7.0])
    )
    assert FittedShaft.from_bend_trace(trace, limit_mm=1.5, residual_mm=0.4) == SHAFT


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"handedness": "both"}, "handedness"),
        ({"rotation_limit_rad": 0.0}, "rotation_limit_rad"),
        ({"rotation_limit_rad": float("nan")}, "rotation_limit_rad"),
        ({"rotation_residual_rad": -1.0}, "rotation_residual_rad"),
        ({"address_s": 1.7}, "Address"),
        ({"finish_s": 1.2}, "Finish"),
    ],
)
def test_context_rejects_unusable_declarations(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _context(**changes)


def test_capture_rejects_events_outside_the_recording_and_unproven_fits() -> None:
    with pytest.raises(ValueError, match="inside the capture"):
        _capture(finish_s=9.0)
    with pytest.raises(ValueError, match="rotation_residual_rad"):
        replace(_capture(), provenance="fitted")
    with pytest.raises(ValueError, match="club"):
        replace(_capture(), rotations={"pelvis": _capture().rotations["pelvis"]})


def test_point_sources_fail_closed_on_missing_declarations() -> None:
    swing = syn.make_swing()
    names = list(swing.rotations)
    context = _context(rotation_residual_rad=1e-7)
    flat = syn.keypoint_sequence(swing, depth=False)
    with pytest.raises(ValueError, match="3-D"):
        capture_from_keypoints(flat, syn.landmark_map(names, "+Z"), context)
    video = syn.keypoint_sequence(swing)
    with pytest.raises(ValueError, match="up axis"):
        capture_from_keypoints(video, syn.landmark_map(names), context)
    unscaled = video.model_copy(update={"metadata": {}})
    with pytest.raises(ValueError, match="metres"):
        capture_from_keypoints(unscaled, syn.landmark_map(names, "+Z"), context)
    with pytest.raises(ValueError, match="clubhead"):
        capture_from_keypoints(
            video, replace(syn.landmark_map(names, "+Z"), clubhead="absent"), context
        )


def test_occluded_marker_removes_only_its_own_segment() -> None:
    swing = syn.make_swing()
    trajectory = syn.marker_trajectory(swing)
    for frame in trajectory.frames:
        frame.markers["thorax_up"].occluded = True
    capture = capture_from_markers(
        trajectory, syn.landmark_map(list(swing.rotations)), _context()
    )
    assert "thorax" not in capture.rotations
    assert "pelvis" in capture.rotations


@pytest.mark.parametrize(
    "changes",
    [
        {"rotation_limit_rad": True},
        {"rotation_limit_rad": "0.01"},
        {"rotation_limit_rad": np.nan},
        {"rotation_limit_rad": np.inf},
        {"address_s": "0"},
        {"address_s": False},
        {"impact_s": True},
        {"plane_window_s": (False, True)},
        {"plane_window_s": ("0", "1")},
        {"rotation_residual_rad": "0"},
        {"rotation_residual_rad": True},
    ],
)
def test_context_rejects_bool_string_and_nonfinite_numbers(changes: dict) -> None:
    with pytest.raises(ValueError):
        replace(_context(), **changes)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lead_mm": True, "droop_mm": 0.0, "limit_mm": 1.0, "residual_mm": 0.0},
        {"lead_mm": 0.0, "droop_mm": "0", "limit_mm": 1.0, "residual_mm": 0.0},
        {"lead_mm": 0.0, "droop_mm": 0.0, "limit_mm": True, "residual_mm": 0.0},
        {"lead_mm": 0.0, "droop_mm": 0.0, "limit_mm": 1.0, "residual_mm": "0"},
        {"lead_mm": np.nan, "droop_mm": 0.0, "limit_mm": 1.0, "residual_mm": 0.0},
        {"lead_mm": 0.0, "droop_mm": 0.0, "limit_mm": np.inf, "residual_mm": 0.0},
    ],
)
def test_fitted_shaft_rejects_bool_string_and_nonfinite_numbers(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        FittedShaft(**kwargs)


def test_landmarks_give_each_segment_a_drawn_line() -> None:
    swing = syn.make_swing()
    names = list(swing.rotations)
    capture = capture_from_markers(
        syn.marker_trajectory(swing), syn.landmark_map(names), _context()
    )
    assert set(capture.lines_m) == set(names)
    points = syn.landmark_points(swing)
    drawn = [points[k] for k in ("club_up", "club_origin", "clubhead")]
    np.testing.assert_allclose(
        capture.lines_m["club"], np.stack(drawn, axis=1), atol=1e-12
    )


@pytest.mark.parametrize("shape", [(376, 2), (375, 2, 3), (376, 1, 3), (376, 2, 2)])
def test_drawn_lines_need_points_on_every_frame(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="lines_m"):
        replace(syn.make_capture(), lines_m={"club": np.zeros(shape)})
