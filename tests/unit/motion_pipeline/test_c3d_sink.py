"""C3D is a terminal export. Read real bytes only from the test boundary."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.sources import RW3Adapter
from tests.helpers.ezc3d_support import require_ezc3d

from .test_rw3_poses import _CAPTURE, _fixture
from .test_sinks_mvnx_17412 import _sample_trajectory

pytestmark = pytest.mark.unit


def test_stationary_rotating_segment(tmp_path: Path) -> None:
    """A quarter turn in place must survive centimetre import and binary export."""
    ezc3d = require_ezc3d()
    capture = _CAPTURE.replace("13\t4\t0", "10\t0\t0")
    capture = (
        capture.split("[Neutral Frame]")[0] + "[Data]" + capture.split("[Data]")[1]
    )
    stream = RW3Adapter().load(_fixture(tmp_path, capture))
    dst = tmp_path / "pose.c3d"
    preview = sinks.inspect_conversion(stream, "c3d")
    result = sinks.write_any(stream, dst)
    receipt = json.loads(Path(f"{dst}.receipt.json").read_bytes())
    assert preview.fidelity == result.fidelity == receipt["fidelity"] == "encoded"
    assert not result.lossy
    saved = ezc3d.c3d(str(dst))
    params = saved["parameters"]
    tag = params["UD_TRIAD"]
    assert tag["SCHEMA"]["value"] == ["ud-triad-v1"]
    assert tag["LENGTH"]["value"][0] == pytest.approx(0.1)
    assert tag["UNITS"]["value"] == ["m"]
    assert tag["HANDEDNESS"]["value"] == ["right"]
    assert tag["AXES"]["value"] == ["local X,Y columns / Z up"]
    assert tag["FIDELITY"]["value"] == ["encoded"]
    assert params["POINT"]["RATE"]["value"][0] == 200
    labels = params["POINT"]["LABELS"]["value"]
    assert labels == [
        "RHand",
        "RHand_X",
        "RHand_Y",
        "RUprArm",
        "RUprArm_X",
        "RUprArm_Y",
    ]
    assert tag["LABELS"]["value"] == labels
    points = saved["data"]["points"][:3].transpose(2, 1, 0)
    np.testing.assert_allclose(points[:, 0], [[0.1, 0, 0]] * 2, atol=1e-7)
    np.testing.assert_allclose(points[:, 1], [[0.2, 0, 0], [0.1, 0.1, 0]], atol=1e-7)
    np.testing.assert_allclose(
        points[:, 2], [[0.1, 0.1, 0], [0.0, 0.0, 0.0]], atol=1e-7
    )


def test_no_invented_pose_or_marker(tmp_path: Path) -> None:
    """Pass ordinary positions through and retain gaps in mixed data."""
    ezc3d = require_ezc3d()
    traj = _sample_trajectory()
    traj.frames[1].markers["RightHand"].occluded = True
    dst = tmp_path / "markers.c3d"
    assert sinks.write_any(traj, dst).fidelity == "exact"
    markers = ezc3d.c3d(str(dst))
    assert "UD_TRIAD" not in markers["parameters"]
    assert markers["parameters"]["POINT"]["LABELS"]["value"] == traj.marker_names
    assert np.isnan(markers["data"]["points"][:3, 1, 1]).all()
    traj.rotations = [{}, {"Pelvis": np.eye(3).tolist()}, {}]
    sinks.write_any(traj, dst)
    mixed = ezc3d.c3d(str(dst))
    assert mixed["parameters"]["UD_TRIAD"]["LABELS"]["value"] == [
        "Pelvis",
        "Pelvis_X",
        "Pelvis_Y",
    ]
    points = mixed["data"]["points"][:3]
    assert np.isnan(points[:, 1:3, ::2]).all()
    assert np.isfinite(points[:, 1:3, 1]).all()
    np.testing.assert_allclose(points[:, 3, 0], markers["data"]["points"][:3, 1, 0])


def test_pose_and_calibration_are_separate(tmp_path: Path) -> None:
    """Preserve pose fidelity even on a conversion with calibration loss."""
    ezc3d = require_ezc3d()
    traj = RW3Adapter().load(_fixture(tmp_path))
    dst = tmp_path / "pose.c3d"
    with pytest.raises(sinks.LossyConversionError):
        sinks.write_any(traj, dst)
    assert not dst.exists()
    result = sinks.write_any(traj, dst, allow_lossy=True)
    assert set(result.dropped_fields) == {"sensor_frames", "neutral_frame"}
    assert result.fidelity == "lossy"
    assert ezc3d.c3d(str(dst))["parameters"]["UD_TRIAD"]["FIDELITY"]["value"] == [
        "encoded"
    ]


@pytest.mark.parametrize(
    "matrix,expected",
    [
        ([[1, 0, 0], [0, 1, 0], [0, 0, -1]], "SO\\(3\\)"),
        ([[1, 0.5, 0], [0, 1, 0], [0, 0, 1]], "orthonormal"),
    ],
)
def test_bad_rotation_is_rejected(
    tmp_path: Path, matrix: list[list[float]], expected: str
) -> None:
    """A reflection or skewed basis is not a segment orientation."""
    traj = _sample_trajectory()
    traj.rotations = [{"Pelvis": np.eye(3).tolist()} for _ in traj.frames]
    traj.rotations[1]["Pelvis"] = matrix
    with pytest.raises(ValueError, match=expected):
        sinks.inspect_conversion(traj, "c3d")
    with pytest.raises(ValueError, match=expected):
        sinks.write_any(traj, tmp_path / "bad.c3d")
    assert not list(tmp_path.iterdir())


def test_rotation_for_missing_segment_names_the_segment(tmp_path: Path) -> None:
    """Report the unknown segment, never a raw mapping error."""
    traj = _sample_trajectory()
    traj.rotations = [{}, {"Ghost": np.eye(3).tolist()}, {}]
    with pytest.raises(ValueError, match="Ghost"):
        sinks.inspect_conversion(traj, "c3d")
    with pytest.raises(ValueError, match="Ghost"):
        sinks.write_any(traj, tmp_path / "ghost.c3d")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("origin", [1e39, 1e8])
def test_float32_unrepresentable_origin_is_rejected(
    tmp_path: Path, origin: float
) -> None:
    """C3D stores float32: refuse overflow and a triad axis lost to rounding."""
    traj = _sample_trajectory()
    traj.rotations = [{"Pelvis": np.eye(3).tolist()} for _ in traj.frames]
    traj.frames[0].markers["Pelvis"].x = origin
    with pytest.raises(ValueError, match="float32"):
        sinks.write_any(traj, tmp_path / "narrow.c3d")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("defect", ["collision", "rotation", "hidden", "timing"])
def test_invalid_pose_fails_before_writing(tmp_path: Path, defect: str) -> None:
    """Reject corrupted pose channels and ambiguous labels in preview too."""
    expected = {
        "collision": "label",
        "rotation": "rotation",
        "hidden": "occluded",
        "timing": "uniform",
    }[defect]
    traj = _sample_trajectory(labels=("A", "A_X" if defect == "collision" else "B"))
    traj.rotations = [{"A": np.eye(3).tolist()} for _ in traj.frames]
    if defect == "rotation":
        traj.rotations[1]["A"][2][2] = -1
    elif defect == "hidden":
        traj.frames[1].markers["A"].occluded = True
    elif defect == "timing":
        traj.frames[1].timestamp = 0.003
    with pytest.raises(ValueError, match=expected):
        sinks.inspect_conversion(traj, ".c3d")
    with pytest.raises(ValueError, match=expected):
        sinks.write_any(traj, tmp_path / "bad.c3d")
    assert not list(tmp_path.iterdir())


def test_cc16_no_intermediate_c3d_reads() -> None:
    """Allow the canonical terminal writer, never a C3D reader or native binding."""
    root = Path(sinks.__file__).parents[1]
    for folder in ("transforms", "sinks", "matching", "ik", "preprocessing"):
        for path in (root / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                names = [alias.name for alias in node.names]
                if isinstance(node, ast.ImportFrom):
                    names.append(node.module or "")
                for name in names:
                    parts = set(name.lower().split("."))
                    assert not parts.intersection(
                        {
                            "c3d",
                            "ezc3d",
                            "import_ezc3d",
                            "c3d_adapter",
                            "c3dadapter",
                            "upstream_mocap_io",
                            "load_any",
                            "load_source",
                            "read_c3d",
                        }
                    ), (path, name)


def test_single_sample_retains_rw3_rate(tmp_path: Path) -> None:
    """One sample has no time delta, so use the measured file rate."""
    ezc3d = require_ezc3d()
    traj = RW3Adapter().load(_fixture(tmp_path))
    traj.frames.pop()
    traj.rotations.pop()
    dst = tmp_path / "single.c3d"
    sinks.write_any(traj, dst, allow_lossy=True)
    assert ezc3d.c3d(str(dst))["parameters"]["POINT"]["RATE"]["value"][0] == 200


def test_y_up_rotates_endpoints_with_origin(tmp_path: Path) -> None:
    """The canonical writer must rotate both the segment and its local basis."""
    ezc3d = require_ezc3d()
    traj = _sample_trajectory(with_calibration=True)
    traj.rotations = [{"Pelvis": np.eye(3).tolist()} for _ in traj.frames]
    dst = tmp_path / "converted.c3d"
    sinks.write_any(traj, dst, allow_lossy=True)
    points = ezc3d.c3d(str(dst))["data"]["points"][:3, :3, 0].T
    np.testing.assert_allclose(points[0], [-0.123456789, -0.987654321, 0.3], atol=1e-7)
    np.testing.assert_allclose(
        points[1:] - points[0], [[0.1, 0, 0], [0, 0, 0.1]], atol=1e-7
    )


def test_schema_fits_one_c3d_parameter() -> None:
    """A C3D parameter dimension has only one byte for the label count."""
    traj = _sample_trajectory()
    frame = traj.frames[0]
    frame.markers = {
        str(i): frame.markers["Pelvis"].model_copy(update={"name": str(i)})
        for i in range(86)
    }
    traj.rotations = [{key: np.eye(3).tolist() for key in frame.markers}, {}, {}]
    with pytest.raises(ValueError, match="label"):
        sinks.inspect_conversion(traj, "c3d")
