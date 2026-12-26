"""Unit tests for the Qualisys QTM TSV mocap sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
)
from src.shared.python.motion_pipeline.sinks import (
    LossyConversionError,
    get_sink,
    list_sinks,
    write_any,
)
from src.shared.python.motion_pipeline.sources.qtm_tsv_adapter import QTMTSVAdapter

pytestmark = pytest.mark.unit


def _sample_markers(*, with_calibration: bool = False) -> MarkerTrajectory:
    frames = [
        MarkerFrame(
            timestamp=i * 0.01,
            frame_index=i + 1,
            markers={
                "HIP": Marker(name="HIP", x=0.123456 * i, y=0.2, z=1.0 + 0.01 * i),
                "CLUB": Marker(
                    name="CLUB",
                    x=0.5,
                    y=-0.25 + 0.02 * i,
                    z=0.9,
                    occluded=(i == 1),
                ),
            },
        )
        for i in range(4)
    ]
    cal = Calibration(id="cal0", source_fps=100.0) if with_calibration else None
    return MarkerTrajectory(id="qtm-syn-1", frames=frames, calibration=cal)


class _DummyProjectable:
    def to_marker_trajectory(self) -> MarkerTrajectory:
        return _sample_markers()


def test_qtm_tsv_sink_registered_and_round_trips_exact_meters(tmp_path: Path) -> None:
    assert "qtm_tsv" in list_sinks()
    sink = get_sink("swing.tsv")
    assert sink.format_name == "qtm_tsv"

    traj = _sample_markers()
    out = tmp_path / "swing.tsv"
    res = write_any(traj, out)
    assert res.path == out
    assert res.format_name == "qtm_tsv"
    assert res.frame_count == 4
    assert res.lossy is False
    assert res.dropped_fields == ()

    loaded = QTMTSVAdapter().load(out)
    assert len(loaded.frames) == 4
    for src_f, dst_f in zip(traj.frames, loaded.frames, strict=True):
        assert math.isclose(src_f.timestamp, dst_f.timestamp, abs_tol=1e-9, rel_tol=0.0)
        for name, src_m in src_f.markers.items():
            if src_m.occluded:
                assert name not in dst_f.markers
                continue
            dst_m = dst_f.markers[name]
            assert math.isclose(src_m.x, dst_m.x, abs_tol=1e-6, rel_tol=0.0)
            assert math.isclose(src_m.y, dst_m.y, abs_tol=1e-6, rel_tol=0.0)
            assert math.isclose(src_m.z, dst_m.z, abs_tol=1e-6, rel_tol=0.0)


def test_qtm_tsv_sink_fails_closed_on_lossy_drops_and_allows_opt_in(
    tmp_path: Path,
) -> None:
    cal_traj = _sample_markers(with_calibration=True)
    out_cal = tmp_path / "cal.tsv"
    with pytest.raises(LossyConversionError):
        write_any(cal_traj, out_cal)
    assert not out_cal.exists()

    res_cal = write_any(cal_traj, out_cal, allow_lossy=True)
    assert res_cal.lossy is True
    assert "calibration" in res_cal.dropped_fields

    out_proj = tmp_path / "proj.tsv"
    with pytest.raises(LossyConversionError):
        write_any(_DummyProjectable(), out_proj)
    res_proj = write_any(_DummyProjectable(), out_proj, allow_lossy=True)
    assert res_proj.lossy is True
    assert "projected_to_markers" in res_proj.dropped_fields


def test_qtm_tsv_sink_rejects_unsupported_payload(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        write_any("not-a-marker-trajectory", tmp_path / "bad.tsv")


def test_qtm_tsv_sink_fails_closed_on_populated_residual_preserving_dest(
    tmp_path: Path,
) -> None:
    traj = MarkerTrajectory(
        id="residual-probe",
        frames=[
            MarkerFrame(
                timestamp=0.0,
                frame_index=1,
                markers={
                    "A": Marker(name="A", x=1.0, y=2.0, z=3.0, residual=0.75),
                },
            )
        ],
    )
    dst = tmp_path / "existing.tsv"
    sentinel = b"PREEXISTING_SENTINEL"
    dst.write_bytes(sentinel)

    with pytest.raises(LossyConversionError):
        write_any(traj, dst)
    assert dst.read_bytes() == sentinel

    res = write_any(traj, dst, allow_lossy=True)
    assert res.lossy is True
    assert "residual" in res.dropped_fields
