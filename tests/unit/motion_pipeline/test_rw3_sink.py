"""Real tagged C3D round trips and adversarial pose inputs for #17897."""

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline import sinks
from src.shared.python.motion_pipeline.sources import C3DAdapter, RW3Adapter
from tests.helpers.ezc3d_support import require_ezc3d

from .test_rw3_poses import _CAPTURE, _fixture

pytestmark = pytest.mark.unit


def test_native_calibration(tmp_path: Path) -> None:
    """Measured mounts and neutral frame survive direct conversion."""
    stream = RW3Adapter().load(_fixture(tmp_path))
    dst = tmp_path / "out.rw3"
    assert sinks.write_any(stream, dst).fidelity == "exact"
    restored = RW3Adapter().load(dst)
    assert restored.sensor_frames == stream.sensor_frames
    assert restored.neutral_frame == stream.neutral_frame


def test_tagged_round_trip(tmp_path: Path) -> None:
    """Recover a stationary hand turning 90 degrees and a moving arm in cm."""
    require_ezc3d()
    from src.shared.python.motion_pipeline.transforms import decode_triads

    capture = _CAPTURE.replace("13\t4\t0", "10\t0\t0").replace(
        "-1\t0\t0\t0\t0\t0\t1\t0\t0\t0\t1\t0\n", "-1\t0\t0\t2\t3\t4\t1\t0\t0\t0\t1\t0\n"
    )
    source = RW3Adapter().load(_fixture(tmp_path, capture))
    c3d = tmp_path / "pose.c3d"
    sinks.write_any(source, c3d, allow_lossy=True)
    raw = C3DAdapter().load_tagged(c3d)
    poses = decode_triads(raw)
    assert len(raw.marker_names) == 6
    assert poses.metadata["fidelity"] == "encoded"
    dst = tmp_path / "out.rw3"
    assert sinks.write_any(poses, dst).fidelity == "encoded"
    assert sinks.inspect_conversion(poses, "rw3", source_path=c3d).fidelity == "lossy"
    rows = dst.read_text().split("[Sensor Frames]\n")[1].split("[Data]")[0]
    assert rows.splitlines() == ["\t".join(["0"] * 12)] * 2
    restored = RW3Adapter().load(dst)
    assert restored.rate_hz == 200
    assert restored.sensor_frames == dict.fromkeys(source.marker_names)
    for i, frame in enumerate(source.frames):
        for name, marker in frame.markers.items():
            other = restored.frames[i].markers[name]
            np.testing.assert_allclose(
                [other.x, other.y, other.z],
                [marker.x, marker.y, marker.z],
                rtol=0,
                atol=1e-7,
            )
            delta = np.array(source.rotations[i][name]).T @ restored.rotations[i][name]
            assert np.arccos(np.clip((delta.trace() - 1) / 2, -1, 1)) < 1e-5


@pytest.mark.parametrize("defect", ["missing", "schema", "parallel", "short", "gap"])
def test_fail_closed(tmp_path: Path, defect: str) -> None:
    """Neither matching suffixes nor plausible positions certify a pose."""
    require_ezc3d()
    from src.shared.python.motion_pipeline.transforms import decode_triads

    path = tmp_path / "pose.c3d"
    sinks.write_any(RW3Adapter().load(_fixture(tmp_path)), path, allow_lossy=True)
    raw = C3DAdapter().load_tagged(path)
    markers = raw.frames[-1].markers
    if defect == "missing":
        del raw.metadata["ud_triad"]
    elif defect == "schema":
        raw.metadata["ud_triad"]["SCHEMA"] = ["unknown"]
    elif defect == "gap":
        del markers["RHand_X"]
    else:
        for attr in ("x", "y", "z"):
            ref = markers["RHand_X" if defect == "parallel" else "RHand"]
            setattr(markers["RHand_Y"], attr, getattr(ref, attr))
    with pytest.raises(ValueError, match="triad"):
        decode_triads(raw)


def test_y_up_basis_and_translation(tmp_path: Path) -> None:
    """Canonical +Y to +Z conversion must also rotate the local axes."""
    require_ezc3d()
    from src.shared.python.motion_pipeline.contracts import Calibration
    from src.shared.python.motion_pipeline.transforms import decode_triads

    stream = RW3Adapter().load(
        _fixture(tmp_path), Calibration(id="y", source_fps=200.0, world_up_axis="+Y")
    )
    path = tmp_path / "turn.c3d"
    sinks.write_any(stream, path, allow_lossy=True)
    decoded = decode_triads(C3DAdapter().load_tagged(path))
    out = tmp_path / "turn.rw3"
    sinks.write_any(decoded, out)
    result = RW3Adapter().load(out)
    hand = result.frames[1].markers["RHand"]
    np.testing.assert_allclose([hand.x, hand.y, hand.z], [0.13, 0, 0.04], atol=1e-7)
    np.testing.assert_allclose(
        result.rotations[1]["RHand"], [[0, -1, 0], [0, 0, -1], [1, 0, 0]], atol=1e-6
    )


@pytest.mark.parametrize("defect", ["time", "occluded", "missing", "rotation"])
def test_bad_pose_rejected_before_write(tmp_path: Path, defect: str) -> None:
    """Even explicit consent to losses cannot supply missing measurements."""
    stream = RW3Adapter().load(_fixture(tmp_path))
    if defect == "time":
        stream.frames[-1].timestamp += 1
    elif defect == "occluded":
        stream.frames[-1].markers["RHand"].occluded = True
    elif defect == "missing":
        stream.rotations[-1].clear()
    else:
        stream.rotations[-1]["RHand"][0][0] = 2.0
    dst = tmp_path / "bad.rw3"
    with pytest.raises(ValueError):
        sinks.write_any(stream, dst, allow_lossy=True)
    assert not dst.exists()


@pytest.mark.parametrize(
    "bad_rate",
    [True, False, float("nan"), float("inf"), float("-inf"), 0, -200.0, "200"],
)
def test_rejects_invalid_sample_rate_edge_cases(
    tmp_path: Path, bad_rate: object
) -> None:
    """Reject bool, non-finite, non-positive, and wrong-type sample rates."""
    from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

    stream = RW3Adapter().load(_fixture(tmp_path))
    data = stream.model_dump()
    data["metadata"] = dict(data["metadata"], fps=bad_rate)
    traj = MarkerTrajectory.model_validate(data)
    dst = tmp_path / "bad_rate.rw3"
    with pytest.raises(ValueError, match="sample rate"):
        sinks.write_any(traj, dst, allow_lossy=True)
    assert not dst.exists()


@pytest.mark.parametrize(
    "bad_length",
    [True, False, float("nan"), float("inf"), float("-inf"), -0.1, "0.1"],
)
def test_rejects_invalid_triad_length_edge_cases(
    tmp_path: Path, bad_length: object
) -> None:
    """Reject bool, non-finite, out-of-range, and wrong-type triad lengths."""
    require_ezc3d()
    from src.shared.python.motion_pipeline.transforms import decode_triads

    path = tmp_path / "pose.c3d"
    sinks.write_any(RW3Adapter().load(_fixture(tmp_path)), path, allow_lossy=True)
    raw = C3DAdapter().load_tagged(path)
    raw.metadata["ud_triad"]["LENGTH"] = [bad_length]
    with pytest.raises(ValueError, match="triad length"):
        decode_triads(raw)
