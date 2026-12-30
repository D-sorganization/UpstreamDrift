"""Regression contracts for SwingLab and capture boundaries."""

from pathlib import Path
from typing import Any
import pytest
import numpy as np
from src.motion_capture.canonical_c3d_exporter import export_markers_to_c3d
from src.shared.python.motion_pipeline import coordinate_frame as cf

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", cf._NON_CRANIAL.pattern.split("|"))
def test_equipment(name: str) -> None:
    labels = [name + "_Head", "LANK", "RANK"]
    assert cf.infer_anatomical_axes(np.eye(3), labels)[0] is None


def test_ball_of_foot_markers_preserve_anatomical_inference() -> None:
    markers = np.array([[0, 1.8, 0], [0.2, 0, 0], [-0.2, 0, 0]])
    names = ["Head", "LeftBallOfFoot", "RightBallOfFoot"]
    assert cf.infer_anatomical_axes(markers, names) == ("+Y", "+X")


@pytest.mark.parametrize(
    "frames", [True, np.bool_(True), 0, -5, 2.7, np.nan, np.inf, 10**400, "1"]
)
def test_window(frames: Any) -> None:
    with pytest.raises(ValueError, match="address_frames"):
        cf.infer_anatomical_axes(np.eye(2, 3), ["Head", "LANK"], address_frames=frames)


@pytest.mark.parametrize("v", [True, np.nan, np.inf, 10**400, -1])
def test_numeric(v: Any) -> None:
    with pytest.raises(cf.CoordinateFrameValidationError):
        cf.verify_proper_rotation(np.eye(3), atol=v)
    if v in (True, np.inf, 10**400):
        with pytest.raises(cf.CoordinateFrameValidationError):
            cf.infer_anatomical_axes(np.full((2, 3), v), ["Head", "LANK"])
    if v != -1:
        with pytest.raises(cf.CoordinateFrameValidationError):
            cf.CANONICAL_ZUP_FRAME.transform_points(np.full((1, 3), v))

    with pytest.raises(cf.CoordinateFrameValidationError):
        cf.verify_proper_rotation(
            np.eye(3, dtype=bool) if v is True else np.full((3, 3), v)
        )


@pytest.mark.parametrize("axis", ["", "bogus", True, 42])
def test_screen(axis: Any) -> None:
    with pytest.raises(cf.CoordinateFrameValidationError):
        cf.resolve_coordinate_frame(y_screen=axis)


def test_export(tmp_path: Path) -> None:
    def export(**kw: Any) -> None:
        export_markers_to_c3d(
            np.zeros((3, 1, 3)), ["Head"], 120, tmp_path / "a.c3d", **kw
        )

    for key in ("units", "export_frame", "source_frame", "up_axis"):
        with pytest.raises(cf.CoordinateFrameValidationError):
            export(**{key: True})
    with pytest.raises(cf.CoordinateFrameConflictError):
        export(source_frame=cf.THREEJS_YUP_FRAME, up_axis="z")
    with pytest.raises(cf.CoordinateFrameConflictError):
        export(export_frame=cf.THREEJS_YUP_FRAME, triad_parameters={"Y_SCREEN": ["Z"]})
    meta: Any = {}
    meta["self"] = meta
    with pytest.raises(cf.CoordinateFrameDepthError):
        export(triad_parameters=meta)
