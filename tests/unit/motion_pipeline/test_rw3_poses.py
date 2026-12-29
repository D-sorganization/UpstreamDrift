"""Synthetic, frozen two-segment RW3 measurements for WP-1 (#17842)."""

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline.sources import (
    RW3Adapter,
    UnverifiedRW3SchemaError,
    load_any,
)

pytestmark = pytest.mark.unit

# Invented centimetre measurements. Neutral and mounting frames differ on purpose.
_ID = "1\t0\t0\t0\t1\t0"
_TURN = "0\t1\t0\t-1\t0\t0"
_CAPTURE = (
    "[Units]\ncms\n[Sample Rate]\n200\n[Samples]\n2\n[Items]\n2\n[Subitems]\n9\n"
    "[Neutral Frame]\n"
    "1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\n"
    "[Sensor Frames]\n"
    "0\t-1\t0\t1\t0\t0\t0\t0\t1\t0\t2\t0\n"
    "0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\n"
    "[Data]\n"
    "RHand|X\tRHand|Y\tRHand|Z\tRHand|Xx\tRHand|Xy\tRHand|Xz\tRHand|Yx\tRHand|Yy\tRHand|Yz\t"
    "RUprArm|X\tRUprArm|Y\tRUprArm|Z\tRUprArm|Xx\tRUprArm|Xy\tRUprArm|Xz\tRUprArm|Yx\tRUprArm|Yy\tRUprArm|Yz\t\n"
    f"10\t0\t0\t{_ID}\t0\t0\t0\t{_ID}\n"
    f"13\t4\t0\t{_TURN}\t0\t0\t0\t{_ID}\n"
)


def _fixture(tmp_path: Path, text: str = _CAPTURE) -> Path:
    path = tmp_path / "synthetic.rw3"
    path.write_text(text, encoding="utf-8-sig", newline="\r\n")
    return path


def test_frozen_neutral_discrepancy_and_round_trip(tmp_path: Path) -> None:
    path = _fixture(tmp_path)
    adapter = RW3Adapter()
    assert adapter.metadata(path).unit_system == "centimeters"
    stream = adapter.load(path)
    assert load_any(path) == stream
    assert stream.frames[1].timestamp == pytest.approx(0.005)
    hand = stream.frames[1].markers["RHand"]
    neutral = stream.neutral_frame
    assert neutral is not None
    # Static neutral estimate misses 50 mm and pi/2 rad in the second sample.
    delta = np.array([hand.x, hand.y, hand.z]) - np.array([0.10, 0, 0])
    assert np.linalg.norm(delta) == pytest.approx(0.05)
    relative = np.transpose(np.array(neutral)[:3, :3]) @ stream.rotations[1]["RHand"]
    assert np.arccos((np.trace(relative) - 1) / 2) == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(relative @ [1, 0, 0], [0, 1, 0])
    mount = stream.sensor_frames["RHand"]
    assert mount is not None
    assert stream.sensor_frames["RUprArm"] is None
    np.testing.assert_allclose(mount.position_m, [0, 0.02, 0])
    np.testing.assert_allclose(mount.rotation, relative)
    output = tmp_path / "roundtrip.rw3"
    adapter.export(stream, output)
    assert adapter.load(output) == stream
    assert adapter.metadata(output).unit_system == "meters"


@pytest.mark.parametrize("bad", ["True", "nan", "inf", "2", "0", ""])
@pytest.mark.parametrize("section", ["Neutral Frame", "Sensor Frames", "Data"])
def test_invalid_axes_fail_closed(tmp_path: Path, bad: str, section: str) -> None:
    before, after = _CAPTURE.split(f"[{section}]")
    if section == "Data":
        broken = after.replace(_ID, bad + _ID[1:], 1)
    else:
        broken = after.replace("1\t", bad + "\t", 1)
    with pytest.raises(UnverifiedRW3SchemaError):
        RW3Adapter().load(_fixture(tmp_path, before + f"[{section}]" + broken))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("[Samples]\n2", "[Samples]\n3"),
        ("[Units]\ncms", "[Units]\ncms\n[Units]\nm"),
        ("RHand|Y", "RHand|X"),
        ("[Sensor Frames]\n0\t-1", "[Sensor Frames]\n0\t1"),
        ("200", "inf"),
        ("13\t4", "13\tnan"),
        ("[Units]\ncms", "[Units]\nfurlongs"),
        ("[Subitems]\n9", "[Subitems]\n9\n[Event Channels]\n1"),
    ],
)
def test_bad_schema(tmp_path: Path, key: str, value: str) -> None:
    with pytest.raises(UnverifiedRW3SchemaError):
        RW3Adapter().load(_fixture(tmp_path, _CAPTURE.replace(key, value, 1)))


@pytest.mark.parametrize("bad", [True, np.bool_(True), float("nan"), -1.0, 0.5])
def test_export_rechecks_third_axis(tmp_path: Path, bad: float) -> None:
    stream = RW3Adapter().load(_fixture(tmp_path))
    stream.rotations[0]["RHand"][2][2] = bad
    out = tmp_path / "invalid.rw3"
    with pytest.raises(ValueError):
        RW3Adapter().export(stream, out)
    assert not out.exists()


def test_count_delta_preserves_every_record(tmp_path: Path) -> None:
    stream = RW3Adapter().load(
        _fixture(tmp_path, _CAPTURE.replace("2\n[Items]", "1\n[Items]"))
    )
    assert stream.declared_samples == 1
    assert stream.num_frames == 2
    assert stream.duration == pytest.approx(0.005)


def test_rounded_axes_and_missing_calibration(tmp_path: Path) -> None:
    data = _CAPTURE.split("[Data]")[1]
    prefix = _CAPTURE.split("[Neutral Frame]")[0]
    angled = data.replace(_TURN, "0.7071\t0.7071\t0\t-0.7071\t0.7071\t0")
    stream = RW3Adapter().load(_fixture(tmp_path, prefix + "[Data]" + angled))
    assert stream.neutral_frame is None and not stream.sensor_frames
    rotation = np.array(stream.rotations[1]["RHand"])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_canonical_json_preserves_pose_and_absent_mount(tmp_path: Path) -> None:
    """The base CIR contract carries all three channels without RW3 type dispatch."""
    from src.shared.python.motion_pipeline.contracts import MarkerTrajectory
    from src.shared.python.motion_pipeline.sinks import write_any

    stream = RW3Adapter().load(_fixture(tmp_path))
    path = tmp_path / "pose.json"
    assert not write_any(stream, path).lossy
    restored = MarkerTrajectory.model_validate_json(path.read_bytes())
    assert restored.rotations == stream.rotations
    assert restored.sensor_frames == stream.sensor_frames
    assert restored.neutral_frame == stream.neutral_frame


@pytest.mark.parametrize("bad", [True, np.bool_(True), np.nan, np.inf, -1, 0.5])
@pytest.mark.parametrize("channel", ["sample", "mount", "neutral"])
def test_cir_validates_every_rotation(tmp_path: Path, channel: str, bad: float) -> None:
    """Reject invalid bases including reflections at the common boundary."""
    from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

    data = RW3Adapter().load(_fixture(tmp_path)).model_dump()
    matrix = {
        "sample": data["rotations"][0]["RHand"],
        "mount": data["sensor_frames"]["RHand"]["rotation"],
        "neutral": data["neutral_frame"],
    }[channel]
    matrix[2][2] = bad
    with pytest.raises(ValueError):
        MarkerTrajectory.model_validate(data)


@pytest.mark.parametrize("suffix", [".trc", ".csv", ".tsv", ".mvnx"])
def test_marker_only_writes_report_pose_loss(tmp_path: Path, suffix: str) -> None:
    """Refuse silent losses before opening the destination."""
    from src.shared.python.motion_pipeline.sinks import LossyConversionError, write_any

    stream = RW3Adapter().load(_fixture(tmp_path))
    path = tmp_path / ("pose" + suffix)
    with pytest.raises(LossyConversionError):
        write_any(stream, path)
    assert not path.exists()
    result = write_any(stream, path, allow_lossy=True)
    assert {"rotations", "sensor_frames", "neutral_frame"} <= set(result.dropped_fields)


def test_registered_sink_requirements() -> None:
    """Each built-in declares the CIR capability it consumes."""
    from src.shared.python.motion_pipeline.sinks import get_sink, list_sinks

    for name in list_sinks():
        joints = name in {"bvh", "opensim_sto_mot"}
        expected = "joint_trajectory" if joints else "marker_trajectory"
        assert get_sink(name).required_capability == expected


@pytest.mark.parametrize("defect", ["count", "label", "mount", "translation", "bottom"])
def test_pose_channels_align_with_samples(tmp_path: Path, defect: str) -> None:
    """Invalid indexing and non-rigid calibration must fail before export."""
    from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

    data = RW3Adapter().load(_fixture(tmp_path)).model_dump()
    if defect == "count":
        data["rotations"].pop()
    elif defect == "label":
        data["rotations"][0]["unknown"] = np.eye(3).tolist()
    elif defect == "mount":
        data["sensor_frames"]["unknown"] = None
    elif defect == "translation":
        data["sensor_frames"]["RHand"]["position_m"] = (0, True, 0)
    else:
        data["neutral_frame"][3][0] = 1
    with pytest.raises(ValueError):
        MarkerTrajectory.model_validate(data)


@pytest.mark.parametrize("flag", [True, np.bool_(True)])
def test_camera_rate_is_not_a_flag(flag: object) -> None:
    """The optional calibration must not convert flags into one hertz."""
    from src.shared.python.motion_pipeline.contracts import Calibration

    with pytest.raises(ValueError):
        Calibration.model_validate({"id": "camera", "source_fps": flag})
