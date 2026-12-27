"""BVH channel layout, offsets and rotation order come from the header (#17477)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline.contracts import JointTrajectory
from src.shared.python.motion_pipeline.sources import bvh_adapter
from src.shared.python.motion_pipeline.sources.bvh_adapter import BVHAdapter

pytestmark = pytest.mark.unit

GOLDEN_BVH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "motion_pipeline"
    / "golden"
    / "sample.bvh"
)

_ROW = "10 95 -30 1 2 3 11 12 13 21 22 23"

_BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 1.0 2.0 3.0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0.0 20.0 0.0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0.0 5.0 0.0
    }
  }
  JOINT Leg
  {
    OFFSET 4.0 -8.0 0.5
    CHANNELS 3 Yrotation Xrotation Zrotation
    End Site
    {
      OFFSET 0.0 -7.0 0.0
    }
  }
}
MOTION
Frames: 1
Frame Time: 0.01
"""


@pytest.fixture(params=["python", "default"])
def parser_path(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run against the pure-Python parser and, when installed, the Rust one."""
    if request.param == "python":
        monkeypatch.setattr(bvh_adapter, "_HAS_RUST", False)
    return str(request.param)


def _load(tmp_path: Path, content: str) -> JointTrajectory:
    path = tmp_path / "clip.bvh"
    path.write_text(content, encoding="utf-8")
    return BVHAdapter().load(path)


@pytest.mark.usefixtures("parser_path")
def test_rotations_stay_with_their_joint_and_exclude_root_position(
    tmp_path: Path,
) -> None:
    traj = _load(tmp_path, _BVH + _ROW + "\n")

    np.testing.assert_allclose(
        np.degrees(traj.frames[0].q), [1, 2, 3, 11, 12, 13, 21, 22, 23], atol=1e-5
    )
    np.testing.assert_allclose(traj.metadata["root_translation"], [[10, 95, -30]])


def test_offsets_axes_and_branch_parents_come_from_the_header(tmp_path: Path) -> None:
    traj = _load(tmp_path, _BVH + _ROW + "\n")
    joints = traj.skeleton.joints

    assert joints["Hips"].axes == ["Z", "X", "Y"]
    assert joints["Leg"].axes == ["Y", "X", "Z"]
    assert joints["Hips"].tpose_offset == [1.0, 2.0, 3.0]
    assert joints["Spine"].tpose_offset == [0.0, 20.0, 0.0]
    assert joints["Leg"].tpose_offset == [4.0, -8.0, 0.5]
    # End Site braces must not pop the enclosing joint.
    assert joints["Leg"].parent == "Hips"
    assert joints["Hips"].children == ["Spine", "Leg"]
    assert traj.metadata["rotation_order_by_joint"] == {
        "Hips": "ZXY",
        "Spine": "ZXY",
        "Leg": "YXZ",
    }


@pytest.mark.usefixtures("parser_path")
def test_bundled_bvh_round_trips(tmp_path: Path) -> None:
    text = GOLDEN_BVH.read_text(encoding="utf-8")
    rows = text.split("Frame Time:")[1].splitlines()[1:]
    source = np.array([[float(v) for v in row.split()] for row in rows if row.strip()])
    # The bundled root never translates, so give every position channel a value.
    source[:, :3] = np.arange(source.shape[0] * 3).reshape(-1, 3)
    header = text.split("Frame Time:")[0] + "Frame Time: 0.0166667\n"
    body = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in source)

    traj = _load(tmp_path, header + body + "\n")

    rebuilt = np.hstack(
        [traj.metadata["root_translation"], np.degrees([f.q for f in traj.frames])]
    )
    np.testing.assert_allclose(rebuilt, source, atol=1e-5)
    offsets = [j.tpose_offset[1] for j in traj.skeleton.joints.values()]
    assert offsets == [0.0, 10.0, 15.0, 20.0, 10.0]


def test_child_position_channels_are_kept_apart_from_rotations(tmp_path: Path) -> None:
    content = _BVH.replace(
        "CHANNELS 3 Yrotation Xrotation Zrotation",
        "CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation",
    )
    row = "10 95 -30 1 2 3 11 12 13 4 5 6 21 22 23"
    traj = _load(tmp_path, content + row + "\n")

    np.testing.assert_allclose(
        np.degrees(traj.frames[0].q), [1, 2, 3, 11, 12, 13, 21, 22, 23], atol=1e-5
    )
    np.testing.assert_allclose(
        traj.metadata["joint_translations"]["Leg"], [[4.0, 5.0, 6.0]]
    )


@pytest.mark.usefixtures("parser_path")
@pytest.mark.parametrize("row", [_ROW.rsplit(" ", 1)[0], _ROW + " 99"])
def test_row_width_mismatch_raises(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError, match="expected 12"):
        _load(tmp_path, _BVH + row + "\n")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("Yrotation Xrotation Zrotation", "Yrotation Xrotation Wrotation", "channel"),
        ("CHANNELS 3 Yrotation", "CHANNELS 4 Yrotation", "CHANNELS"),
        ("Yrotation Xrotation Zrotation", "Yrotation Xrotation Xrotation", "repeat"),
        ("OFFSET 4.0 -8.0 0.5", "OFFSET 4.0 -8.0", "OFFSET"),
        ("JOINT Leg", "JOINT Spine", "Duplicate"),
    ],
)
def test_malformed_header_raises(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, _BVH.replace(old, new) + _ROW + "\n")
