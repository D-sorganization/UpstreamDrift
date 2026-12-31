"""Exercise the real lift worker's frame selection without a display or native solve."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python import (
    _msk_lift_render_worker as worker,
    msk_lift_arm_reach as arms,
    msk_lift_ik_id as ikid,
    msk_lift_model as models,
    msk_lift_muscles as muscles,
    msk_lift_video_motion as motion,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("frame_limit", "expected"),
    [(2, []), (3, [0.25]), (None, [0.25, 0.75])],
)
def test_render_solves_only_for_visible_activation_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    frame_limit: int | None,
    expected: list[float],
) -> None:
    """A prefix can miss the active window even when its IK grid includes it."""
    targets = Mock(time_s=np.array([0.0, 0.5]))
    window = Mock(time_s=np.array([0.0, 0.1]))
    ik = SimpleNamespace(q=np.zeros((2, 1)), coordinates=["knee"])
    build = Mock()
    setup = Mock(return_value=(build, Mock()))
    monkeypatch.setattr(motion, "resolve_base_model", lambda: tmp_path)
    monkeypatch.setattr(motion, "lift_targets", Mock(return_value=window))
    monkeypatch.setattr(ikid, "bundle_segment_scales", Mock(return_value={}))
    monkeypatch.setattr(arms, "reaching_lift_build", setup)
    monkeypatch.setattr(ikid, "pelvis_landmark_targets", Mock())
    monkeypatch.setattr(ikid, "run_inverse_kinematics", Mock(return_value=ik))
    monkeypatch.setattr(models, "build_lift_model", Mock(return_value=build))
    monkeypatch.setattr(
        motion,
        "solve_full_lift_motion_targets",
        Mock(return_value=(targets, (0.20005, 0.3), np.zeros((2, 3)))),
    )
    solve = Mock(return_value=SimpleNamespace(activations=np.array([[0.25], [0.75]])))
    monkeypatch.setattr(ikid, "run_inverse_dynamics", Mock())
    monkeypatch.setattr(muscles, "_make_muscles_rigid_tendon", Mock())
    monkeypatch.setattr(muscles, "MuscleBasis", Mock())
    monkeypatch.setattr(muscles, "leg_coordinates", lambda: ["knee"])
    monkeypatch.setattr(muscles, "_solve_lift_frames", solve)
    monkeypatch.setattr(worker, "require_virtual_display", Mock())
    monkeypatch.setattr(worker, "import_opensim", Mock())
    monkeypatch.setattr(
        worker, "_setup_visualizer", Mock(return_value=(Mock(), Mock()))
    )
    monkeypatch.setattr(
        worker,
        "_setup_camera_and_viewport",
        Mock(return_value=((0, 2, 0, 2), 1, (0, 0, 0), 1, 20)),
    )
    monkeypatch.setattr(worker, "grab_window", lambda: np.zeros((2, 2, 3), np.uint8))
    monkeypatch.setattr(worker, "draw_lift_legend", Mock())
    monkeypatch.setattr(worker, "FRAME_SETTLE_S", 0)
    monkeypatch.setattr(worker.imageio, "get_writer", Mock())
    neutral, recolor = Mock(), Mock()
    monkeypatch.setattr(worker, "_set_neutral_muscles", neutral)
    monkeypatch.setattr(worker, "_recolor_muscles", recolor)
    job = {
        "lift": "squat",
        "view": "side",
        "fps": 10,
        "speed": 1,
        "frames": frame_limit,
        "width": 2,
        "height": 2,
        "overlay": "none",
        "out_path": str(tmp_path / "preview.mp4"),
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger=worker.logger.name):
        worker.run_worker(path)
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == worker.logger.name
    ] == [
        "Lift render: preparing motion",
        "Lift render: initializing Simbody",
        "Lift render: capturing frames",
        "Lift render: encoding video",
        "Lift render: complete",
    ]
    setup.assert_called_once()
    assert solve.call_count == int(bool(expected))
    assert [call.args[-1].item() for call in recolor.call_args_list] == expected
    assert neutral.call_count == (frame_limit or 6) - len(expected)
