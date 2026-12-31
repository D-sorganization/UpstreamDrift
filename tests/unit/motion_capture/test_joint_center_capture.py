"""Synthetic-fixture tests for the estimated-joint-centre C3D importer (#18192)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_capture.joint_center_capture import (
    JointCenterCapture,
    PinholeCamera,
    capture_from_c3d_fields,
    load_joint_center_c3d,
)

pytestmark = pytest.mark.unit

RATE, FRAMES = 100.0, 40


def _entry(value: Any) -> dict[str, Any]:
    return {"value": value}


def _fields(rate_source: str = "tempo", forces: bool = True) -> dict[str, Any]:
    right, down, forward = np.eye(3)[0], -np.eye(3)[2], np.eye(3)[1]
    axes = np.stack([right, down, forward], axis=1)
    return {
        "POINT": {
            "LABELS": _entry(["hip", "knee"]),
            "RATE": _entry([RATE]),
            "UNITS": _entry(["mm"]),
        },
        "ANALOG": {
            "LABELS": _entry(["Fz1"] if forces else []),
            "UNITS": _entry(["N"] if forces else []),
            "RATE": _entry([2 * RATE]),
        },
        "EVENT": {
            "LABELS": _entry(["P1", "P7"]),
            "TIMES": _entry([[0.0, 0.0], [0.05, 0.302]]),
        },
        "CAMERAS": {
            "LABELS": _entry(["FO"]),
            "POSITION": _entry([[0.0], [-4000.0], [1000.0]]),
            "AXES": _entry(axes[:, :, None]),
            "INTRINSIC": _entry(
                np.array([[1000.0, 0, 360], [0, 1000, 640], [0, 0, 1]])[:, :, None]
            ),
            "IMAGE_SIZE": _entry([[720], [1280]]),
        },
        "PROCESSING": {"HEIGHT": _entry([1800.0])},
        "VENDOR": {"RATE_SOURCE": _entry([rate_source])},
    }


def _points() -> np.ndarray:
    points = np.zeros((4, 2, FRAMES))
    points[2, 0], points[2, 1] = 1000.0, 550.0
    points[0] = np.arange(FRAMES)
    return points


def _capture(**kwargs: Any) -> JointCenterCapture:
    samples = np.arange(2.0 * FRAMES)[None, None]
    if not kwargs.get("forces", True):
        samples = np.zeros((1, 0, 2 * FRAMES))
    return capture_from_c3d_fields(_fields(**kwargs), _points(), samples)


def test_units_events_and_separate_clocks() -> None:
    capture = _capture()
    assert capture.point("hip")[3] == pytest.approx([0.003, 0.0, 1.0])
    assert capture.rigid_length_m("hip", "knee") == pytest.approx((0.45, 0.0))
    assert (capture.event_frame("P1"), capture.event_frame("P7")) == (5, 30)
    assert capture.channel_rate_hz == 2 * RATE
    assert len(capture.channels["Fz1"]) == 2 * FRAMES
    assert capture.height_m == pytest.approx(1.8)
    assert capture.body_mass_kg is None


def test_missing_forces_and_unknown_time_base_are_stated_not_guessed() -> None:
    capture = _capture(rate_source="unknown", forces=False)
    assert capture.channels == {}
    assert not capture.has_known_time_base
    assert _capture().has_known_time_base


def test_camera_projection_follows_file_convention() -> None:
    camera = _capture().cameras["FO"]
    pixels, depth = camera.project(np.array([[0.4, 0.0, 1.0], [0.0, -9.0, 1.0]]))
    assert pixels[0] == pytest.approx([460.0, 640.0])
    assert depth[0] == pytest.approx(4.0)
    above, _ = camera.project(np.array([0.0, 0.0, 1.4]))
    assert above == pytest.approx([360.0, 540.0])
    assert np.isnan(pixels[1]).all()


@pytest.mark.parametrize("units", ["", "furlong"])
def test_undeclared_unit_is_rejected(units: str) -> None:
    fields = _fields()
    fields["POINT"]["UNITS"] = _entry([units])
    with pytest.raises(ValueError, match="unit"):
        capture_from_c3d_fields(fields, _points(), np.zeros((1, 1, 1)))


def test_missing_points_and_bad_queries_are_rejected() -> None:
    points = _points()
    points[0, 0, 3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        capture_from_c3d_fields(_fields(), points, np.zeros((1, 1, 1)))
    with pytest.raises(ValueError, match="Unknown point"):
        _capture().point("elbow")
    with pytest.raises(ValueError, match="Unknown event"):
        _capture().event_frame("P4")
    with pytest.raises(ValueError, match="orthonormal"):
        PinholeCamera("x", np.zeros(3), 2 * np.eye(3), np.eye(3), (1, 1))


def test_event_outside_capture_is_rejected() -> None:
    fields = _fields()
    fields["EVENT"]["TIMES"] = _entry([[0.0, 0.0], [0.05, 9.0]])
    with pytest.raises(ValueError, match="outside"):
        capture_from_c3d_fields(fields, _points(), np.zeros((1, 1, 1)))


def test_round_trip_through_a_real_c3d_file(tmp_path: Path) -> None:
    ezc3d = pytest.importorskip("ezc3d")
    document = ezc3d.c3d()
    document["parameters"]["POINT"]["RATE"]["value"] = [RATE]
    document["parameters"]["POINT"]["LABELS"]["value"] = ["hip", "knee"]
    document["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    points = _points()
    points[3] = 1.0
    document["data"]["points"] = points
    document.add_parameter("VENDOR", "RATE_SOURCE", ["unknown"])
    path = tmp_path / "synthetic.c3d"
    document.write(str(path))
    capture = load_joint_center_c3d(path)
    assert capture.point("knee")[7] == pytest.approx([0.007, 0.0, 0.55])
    assert capture.events_s == {}
    assert not capture.has_known_time_base
    with pytest.raises(ValueError, match="No capture file"):
        load_joint_center_c3d(tmp_path / "absent.c3d")
