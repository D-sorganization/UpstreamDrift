"""Unit tests for Lane A CSV and JSON mocap sink adapters (Refs #17412)."""

from __future__ import annotations

import json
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
from src.shared.python.motion_pipeline.sources import load_any

pytestmark = pytest.mark.unit


def _sample_trajectory(
    *, with_calibration: bool = False, with_subject_id: bool = False
) -> MarkerTrajectory:
    """Build a small deterministic MarkerTrajectory in SI meters."""
    calibration = (
        Calibration(
            id="cal_01", source_fps=100.0, unit_system="meters", world_up_axis="+Z"
        )
        if with_calibration
        else None
    )
    frames = [
        MarkerFrame(
            timestamp=0.0,
            frame_index=1,
            markers={
                "HIP": Marker(name="HIP", x=0.1, y=0.2, z=0.9),
                "CLUB": Marker(name="CLUB", x=0.4, y=-0.1, z=0.5),
            },
        ),
        MarkerFrame(
            timestamp=0.01,
            frame_index=2,
            markers={
                "HIP": Marker(name="HIP", x=0.11, y=0.21, z=0.91),
                "CLUB": Marker(name="CLUB", x=0.42, y=-0.08, z=0.52),
            },
        ),
    ]
    return MarkerTrajectory(
        id="csv_json_test",
        frames=frames,
        calibration=calibration,
        subject_id="subj_01" if with_subject_id else None,
        metadata={"fps": 100.0, "note": "synthetic"},
    )


def test_csv_and_json_sinks_are_registered() -> None:
    """Both csv and json sinks register automatically with the sink registry."""
    sinks = list_sinks()
    assert "csv" in sinks
    assert "json" in sinks
    assert get_sink("csv").format_name == "csv"
    assert get_sink(Path("out.csv")).format_name == "csv"
    assert get_sink("json").format_name == "json"
    assert get_sink(Path("out.json")).format_name == "json"


def test_csv_sink_round_trips_through_csv_adapter(tmp_path: Path) -> None:
    """CSVSinkAdapter emits frame,timestamp,x_*/y_*/z_* readable by CSVAdapter."""
    traj = _sample_trajectory()
    out = tmp_path / "markers.csv"

    receipt = write_any(traj, out)
    assert receipt.format_name == "csv"
    assert receipt.frame_count == 2
    assert receipt.lossy is False
    assert receipt.dropped_fields == ()

    seq = load_any(out)
    assert len(seq.frames) == 2
    assert seq.metadata["joints"] == ["CLUB", "HIP"]
    assert math.isclose(seq.frames[0].timestamp, 0.0, abs_tol=1e-6)
    assert math.isclose(seq.frames[1].timestamp, 0.01, abs_tol=1e-6)
    hip_idx = seq.metadata["joints"].index("HIP")
    hip_0 = seq.frames[0].keypoints[hip_idx]
    assert math.isclose(hip_0.x, 0.1, abs_tol=1e-6)
    assert math.isclose(hip_0.y, 0.2, abs_tol=1e-6)
    assert math.isclose(hip_0.z, 0.9, abs_tol=1e-6)


def test_csv_sink_fails_closed_on_calibration_and_non_finite(tmp_path: Path) -> None:
    """CSVSinkAdapter refuses silent calibration drops and non-finite coordinates."""
    cal_traj = _sample_trajectory(with_calibration=True)
    out = tmp_path / "cal.csv"
    with pytest.raises(LossyConversionError, match="calibration"):
        write_any(cal_traj, out)
    assert not out.exists()

    receipt = write_any(cal_traj, out, allow_lossy=True)
    assert receipt.lossy is True
    assert "calibration" in receipt.dropped_fields

    bad_marker = Marker.model_construct(
        name="HIP", x=float("nan"), y=0.0, z=0.0, confidence=1.0, occluded=False
    )
    bad_frame = MarkerFrame.model_construct(
        timestamp=0.0, frame_index=1, markers={"HIP": bad_marker}
    )
    bad_traj = MarkerTrajectory.model_construct(
        id="bad_csv", frames=[bad_frame], calibration=None, subject_id=None, metadata={}
    )
    bad_out = tmp_path / "bad.csv"
    with pytest.raises(ValueError, match="Non-finite"):
        write_any(bad_traj, bad_out)
    assert not bad_out.exists()


@pytest.mark.parametrize("field", ["subject_id", "residual"])
def test_csv_sink_refuses_to_drop_a_field_unless_opted_in(
    tmp_path: Path, field: str
) -> None:
    """Each field CSV cannot hold is refused by default and named when dropped."""
    traj = _sample_trajectory(with_subject_id=field == "subject_id")
    if field == "residual":
        # Only the last frame has one, and 0.0 is a real residual.
        club = traj.frames[-1].markers["CLUB"]
        measured = club.model_copy(update={"residual": 0.0})
        traj.frames[-1].markers["CLUB"] = measured
    out = tmp_path / "lossy.csv"
    out.write_text("KEEP", encoding="utf-8")

    with pytest.raises(LossyConversionError, match=field):
        write_any(traj, out)
    assert out.read_text(encoding="utf-8") == "KEEP"

    receipt = write_any(traj, out, allow_lossy=True)
    assert receipt.lossy is True
    assert receipt.dropped_fields == (field,)
    assert len(load_any(out).frames) == 2


@pytest.mark.parametrize(
    "name", ["", "L,SHO", "L;SHO", 'L"SHO', "L\nSHO", "HIP\n", "HIP\r", "HIP\r\n"]
)
def test_csv_sink_refuses_marker_names_its_reader_cannot_reopen(
    tmp_path: Path, name: str
) -> None:
    """A name that breaks the header is refused without overwriting existing files."""
    traj = _sample_trajectory()
    traj.frames[0].markers[name] = Marker(name=name, x=0.5, y=0.2, z=1.0)
    out = tmp_path / "names.csv"
    out.write_text("KEEP", encoding="utf-8")

    with pytest.raises(ValueError, match="marker name"):
        write_any(traj, out)
    assert out.read_text(encoding="utf-8") == "KEEP"


def test_csv_sink_keeps_ordinary_marker_names(tmp_path: Path) -> None:
    """Spaces, slashes and accents in a marker name survive a round trip."""
    traj = _sample_trajectory()
    for name in ("L SHO", "T10/left", "tête"):
        traj.frames[0].markers[name] = Marker(name=name, x=0.5, y=0.2, z=1.0)
    out = tmp_path / "names.csv"

    write_any(traj, out)

    assert {"L SHO", "T10/left", "tête"} <= set(load_any(out).metadata["joints"])


def test_csv_sink_refuses_a_take_with_no_visible_marker(tmp_path: Path) -> None:
    """A table of blank cells cannot be reopened, so it is refused."""
    traj = _sample_trajectory()
    for frame in traj.frames:
        for name, marker in frame.markers.items():
            frame.markers[name] = marker.model_copy(update={"occluded": True})
    out = tmp_path / "blank.csv"

    with pytest.raises(ValueError, match="visible marker"):
        write_any(traj, out)
    assert not out.exists()


def test_json_sink_round_trips_losslessly_with_calibration(tmp_path: Path) -> None:
    """JSONSinkAdapter preserves calibration, subject_id, and metadata losslessly."""
    traj = _sample_trajectory(with_calibration=True, with_subject_id=True)
    out = tmp_path / "markers.json"

    receipt = write_any(traj, out)
    assert receipt.format_name == "json"
    assert receipt.frame_count == 2
    assert receipt.lossy is False
    assert receipt.dropped_fields == ()

    raw = json.loads(out.read_text(encoding="utf-8"))
    reloaded = MarkerTrajectory.model_validate(raw)
    assert reloaded.id == traj.id
    assert reloaded.subject_id == "subj_01"
    assert reloaded.metadata == {"fps": 100.0, "note": "synthetic"}
    assert reloaded.calibration is not None
    assert reloaded.calibration.source_fps == 100.0
    assert reloaded.calibration.world_up_axis == "+Z"
    assert reloaded.frames[1].markers["CLUB"].x == pytest.approx(0.42)


def test_json_sink_rejects_non_finite_and_unsupported_payload(tmp_path: Path) -> None:
    """JSONSinkAdapter refuses non-finite values and unknown payload types."""
    bad_marker = Marker.model_construct(
        name="HIP", x=float("inf"), y=0.0, z=0.0, confidence=1.0, occluded=False
    )
    bad_frame = MarkerFrame.model_construct(
        timestamp=0.0, frame_index=1, markers={"HIP": bad_marker}
    )
    bad_traj = MarkerTrajectory.model_construct(
        id="bad_json",
        frames=[bad_frame],
        calibration=None,
        subject_id=None,
        metadata={},
    )
    with pytest.raises(ValueError, match="Non-finite|Out of range"):
        write_any(bad_traj, tmp_path / "bad.json")

    with pytest.raises(LossyConversionError):
        write_any(object(), tmp_path / "obj.json")


def test_csv_sink_preserves_exact_header_order_and_binary64_precision(
    tmp_path: Path,
) -> None:
    """CSVSinkAdapter emits exact sorted header order and lossless binary64 floats."""
    traj = MarkerTrajectory(
        id="csv_precision",
        frames=[
            MarkerFrame(
                timestamp=0.12345678912345678,
                frame_index=1,
                markers={
                    "HIP": Marker(
                        name="HIP",
                        x=0.12345678912345678,
                        y=1.234567891234568,
                        z=-0.9876543219876543,
                    ),
                    "CLUB": Marker(name="CLUB", x=0.4, y=-0.1, z=0.5),
                },
            )
        ],
        calibration=None,
        subject_id=None,
        metadata={},
    )
    out = tmp_path / "precision.csv"
    receipt = write_any(traj, out)
    assert receipt.lossy is False
    assert receipt.dropped_fields == ()

    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "frame,timestamp,x_CLUB,y_CLUB,z_CLUB,x_HIP,y_HIP,z_HIP"

    seq = load_any(out)
    assert seq.frames[0].timestamp == 0.12345678912345678
    hip_idx = seq.metadata["joints"].index("HIP")
    hip = seq.frames[0].keypoints[hip_idx]
    assert hip.x == 0.12345678912345678
    assert hip.y == 1.234567891234568
    assert hip.z == -0.9876543219876543


@pytest.mark.parametrize(
    "metadata",
    [
        {"peak": math.nan},
        {"peak": math.inf},
        {"peak": -math.inf},
        {"nested": {"a": [1.0, math.nan]}},
        {"nested": [math.inf]},
    ],
)
def test_json_sink_rejects_non_finite_metadata_preserving_dest(
    tmp_path: Path, metadata: dict[str, object]
) -> None:
    """JSONSinkAdapter rejects non-finite metadata before Pydantic turns it into null."""
    traj = MarkerTrajectory(
        id="bad_meta",
        frames=[
            MarkerFrame(
                timestamp=0.0,
                frame_index=1,
                markers={"HIP": Marker(name="HIP", x=0.1, y=0.2, z=0.3)},
            )
        ],
        calibration=None,
        subject_id=None,
        metadata=metadata,
    )
    out = tmp_path / "existing.json"
    sentinel = b"PREEXISTING_SENTINEL"
    out.write_bytes(sentinel)

    with pytest.raises(ValueError, match="Non-finite"):
        write_any(traj, out)
    assert out.read_bytes() == sentinel
