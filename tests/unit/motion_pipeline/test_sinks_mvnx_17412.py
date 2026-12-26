"""Unit tests for Xsens MVNX (.mvnx) mocap sink adapter (#17412)."""

from __future__ import annotations

from pathlib import Path

import defusedxml.ElementTree as ET
import pytest

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
)
from src.shared.python.motion_pipeline.sinks import (
    LossyConversionError,
    MVNXSinkAdapter,
    get_sink,
    list_sinks,
    write_any,
)
from src.shared.python.motion_pipeline.sources.mvnx_adapter import MVNXAdapter

pytestmark = pytest.mark.unit


def _sample_trajectory(
    *,
    with_calibration: bool = False,
    with_residual: bool = False,
    labels: tuple[str, str] = ("Pelvis", "RightHand"),
) -> MarkerTrajectory:
    cal = (
        Calibration(
            intrinsic_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            extrinsic_matrix=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            camera_id="cam0",
        )
        if with_calibration
        else None
    )
    frames = [
        MarkerFrame(
            timestamp=i * 0.01,
            frame_index=i,
            markers={
                labels[0]: Marker(
                    name=labels[0],
                    x=-0.123456789 + i * 0.01,
                    y=0.234567891,
                    z=0.987654321,
                    residual=0.002 if with_residual and i == 1 else None,
                    occluded=False,
                ),
                labels[1]: Marker(
                    name=labels[1],
                    x=0.345678912 + i * 0.02,
                    y=-0.456789123,
                    z=1.123456789,
                    residual=None,
                    occluded=False,
                ),
            },
        )
        for i in range(3)
    ]
    return MarkerTrajectory(id="mvnx_test", frames=frames, calibration=cal)


class _DuckSixDOF:
    """Minimal stand-in implementing ``to_marker_trajectory()``."""

    def __init__(self, traj: MarkerTrajectory) -> None:
        self._traj = traj

    def to_marker_trajectory(self) -> MarkerTrajectory:
        return self._traj


def test_mvnx_sink_registered_and_round_trips_within_tolerance(tmp_path: Path) -> None:
    assert "mvnx" in list_sinks()
    assert isinstance(get_sink("mvnx"), MVNXSinkAdapter)
    out = tmp_path / "out.mvnx"
    assert isinstance(get_sink(out), MVNXSinkAdapter)

    traj = _sample_trajectory()
    result = write_any(traj, out)
    assert result.format_name == "mvnx"
    assert result.frame_count == 3
    assert result.lossy is False
    assert result.dropped_fields == ()

    root = ET.fromstring(out.read_text(encoding="utf-8"))
    assert root.tag == "mvnx"
    assert root.attrib["version"] == "4"
    subject = root.find("subject")
    assert subject is not None
    assert subject.attrib["segmentCount"] == "2"

    assert MVNXAdapter.supports(out) is True
    loaded = MVNXAdapter().load(out)
    assert isinstance(loaded, MarkerTrajectory)
    assert len(loaded.frames) == 3
    for src_f, dst_f in zip(traj.frames, loaded.frames, strict=True):
        assert dst_f.timestamp == pytest.approx(src_f.timestamp, abs=1e-9)
        assert list(dst_f.markers) == list(src_f.markers)
        for name, src_m in src_f.markers.items():
            dst_m = dst_f.markers[name]
            assert dst_m.x == pytest.approx(src_m.x, abs=1e-12)
            assert dst_m.y == pytest.approx(src_m.y, abs=1e-12)
            assert dst_m.z == pytest.approx(src_m.z, abs=1e-12)


def test_mvnx_sink_fails_closed_on_lossy_drops_and_allows_opt_in(
    tmp_path: Path,
) -> None:
    cases = [
        (_sample_trajectory(with_calibration=True), ("calibration",)),
        (_sample_trajectory(with_residual=True), ("residual",)),
        (_DuckSixDOF(_sample_trajectory()), ("projected_to_markers",)),
    ]
    for idx, (payload, expected_drops) in enumerate(cases):
        dst = tmp_path / f"lossy_{idx}.mvnx"
        dst.write_text("SENTINEL", encoding="utf-8")
        with pytest.raises(LossyConversionError):
            write_any(payload, dst)
        assert dst.read_text(encoding="utf-8") == "SENTINEL"

        res = write_any(payload, dst, allow_lossy=True)
        assert res.lossy is True
        for field in expected_drops:
            assert field in res.dropped_fields


def test_mvnx_sink_rejects_invalid_payloads_and_frames(tmp_path: Path) -> None:
    dst = tmp_path / "bad.mvnx"
    with pytest.raises(TypeError):
        write_any({"not": "a trajectory"}, dst)

    empty = MarkerTrajectory(id="empty", frames=[])
    with pytest.raises(ValueError, match="empty"):
        write_any(empty, dst)

    neg_ts = _sample_trajectory()
    neg_ts.frames[0].timestamp = -0.01
    with pytest.raises(ValueError, match="negative"):
        write_any(neg_ts, dst)

    non_mono = _sample_trajectory()
    non_mono.frames[2].timestamp = 0.0
    with pytest.raises(ValueError, match="monotonic"):
        write_any(non_mono, dst)

    non_finite = _sample_trajectory()
    non_finite.frames[0].markers["Pelvis"].x = float("nan")
    with pytest.raises(ValueError, match="finite"):
        write_any(non_finite, dst)

    occluded = _sample_trajectory()
    occluded.frames[1].markers["RightHand"].occluded = True
    with pytest.raises(ValueError, match="occluded"):
        write_any(occluded, dst)

    missing = _sample_trajectory()
    del missing.frames[2].markers["RightHand"]
    with pytest.raises(ValueError, match="segment"):
        write_any(missing, dst)

    blank_name = _sample_trajectory(labels=("Pelvis", "   "))
    with pytest.raises(ValueError, match="label"):
        write_any(blank_name, dst)


def test_mvnx_sink_escapes_xml_special_characters_in_labels(tmp_path: Path) -> None:
    labels = ("L_Hand&Grip", "Seg<1>")
    traj = _sample_trajectory(labels=labels)
    out = tmp_path / "escaped.mvnx"
    write_any(traj, out)
    loaded = MVNXAdapter().load(out)
    assert tuple(loaded.frames[0].markers) == labels
