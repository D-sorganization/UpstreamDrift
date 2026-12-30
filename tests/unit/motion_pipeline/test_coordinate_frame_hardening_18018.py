"""Regression contracts for SwingLab and capture boundaries."""

from pathlib import Path
from typing import Any
import pytest
import numpy as np
from src.motion_capture.canonical_c3d_exporter import export_markers_to_c3d
from src.shared.python.motion_pipeline import coordinate_frame as cf

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name",
    [
        "Driver",
        "Iron",
        "Wood",
        "Wedge",
        "Putter",
        "Club",
        "Shaft",
        "Hosel",
        "Grip",
        "Ball",
        "Femoral",
        "Humeral",
        "Humerus",
        "Metatarsal",
        "Radial",
        "Fibula",
    ],
)
def test_equipment(name: str) -> None:
    assert (
        cf.infer_anatomical_axes(np.eye(3), [name + "_Head", "LANK", "RANK"])[0] is None
    )


def test_ball_of_foot_markers_preserve_anatomical_inference() -> None:
    """Non-cranial head filter must not drop foot markers like BallOfFoot."""
    markers = np.array(
        [
            [0.0, 1.8, 0.0],
            [0.2, 0.0, 0.0],
            [-0.2, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert cf.infer_anatomical_axes(
        markers, ["Head", "LeftBallOfFoot", "RightBallOfFoot"]
    ) == ("+Y", "+X")


@pytest.mark.parametrize(
    "frames", [True, np.bool_(True), 0, -5, 2.7, np.nan, np.inf, 10**400, "1"]
)
def test_window(frames: Any) -> None:
    with pytest.raises(ValueError, match="address_frames"):
        cf.infer_anatomical_axes(
            np.eye(3), ["Head", "LANK", "RANK"], address_frames=frames
        )


@pytest.mark.parametrize("v", [True, np.inf, 10**400])
def test_markers(v: Any) -> None:
    with pytest.raises(ValueError):
        cf.infer_anatomical_axes(np.full((2, 3), v), ["Head", "LANK"])


def test_override() -> None:
    state = cf.init_viewer_frame_state(None, None, y_screen="+Z")
    assert state.apply_user_override("+Y", "+X", confirmed=True).spec.screen_mismatch


@pytest.mark.parametrize("axis", ["z", "invalid", True, None])
def test_export(axis: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="up_axis"):
        export_markers_to_c3d(
            np.zeros((3, 2, 3)),
            ["Head", "LANK"],
            120,
            tmp_path / "out.c3d",
            up_axis=axis,
            source_frame=cf.THREEJS_YUP_FRAME,
        )


def test_cycle(tmp_path: Path) -> None:
    meta: Any = {}
    meta["self"] = meta
    with pytest.raises(ValueError, match="metadata"):
        export_markers_to_c3d(
            np.zeros((3, 2, 3)),
            ["Head", "LANK"],
            120,
            tmp_path / "out.c3d",
            triad_parameters=meta,
        )
