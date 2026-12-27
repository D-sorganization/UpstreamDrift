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
    subject_id: str | None = None,
) -> MarkerTrajectory:
    cal = Calibration(id="cal0", source_fps=100.0) if with_calibration else None
    frames = [
        MarkerFrame(
            timestamp=i * 0.01,
            frame_index=i,
            markers={
                labels[0]: Marker(
                    name=labels[0],
                    x=-0.123456789 + i * 0.01,
                    y=0.1 + 0.2,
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
    return MarkerTrajectory(
        id="mvnx_test", frames=frames, calibration=cal, subject_id=subject_id
    )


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
            assert dst_m.x == src_m.x
            assert dst_m.y == src_m.y
            assert dst_m.z == src_m.z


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

    empty = MarkerTrajectory.model_construct(id="empty", frames=[], calibration=None)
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
    labels = ('L_Hand&"Grip"', "Seg<1>\nLine2\tTab\rCR")
    traj = _sample_trajectory(labels=labels)
    traj.id = 'subj\n"1"\t<x>'
    out = tmp_path / "escaped.mvnx"
    write_any(traj, out)
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    subject = root.find("subject")
    assert subject is not None
    assert subject.attrib["label"] == traj.id
    loaded = MVNXAdapter().load(out)
    assert tuple(loaded.frames[0].markers) == labels

    colliding = ("Hand\nTip", "Hand Tip")
    col_traj = _sample_trajectory(labels=colliding)
    col_out = tmp_path / "colliding.mvnx"
    col_res = write_any(col_traj, col_out)
    assert col_res.lossy is False
    assert col_res.dropped_fields == ()
    col_loaded = MVNXAdapter().load(col_out)
    assert tuple(col_loaded.frames[0].markers) == colliding


@pytest.mark.parametrize("bad_char", ["\x00", "\x0b", "\ufffe", "\ud800"])
def test_mvnx_sink_rejects_forbidden_xml_chars_and_surrogates_preserving_dest(
    tmp_path: Path, bad_char: str
) -> None:
    seg_dst = tmp_path / "bad_seg.mvnx"
    seg_dst.write_text("SENTINEL", encoding="utf-8")
    seg_traj = _sample_trajectory(labels=(f"Seg{bad_char}A", "RightHand"))
    with pytest.raises(ValueError, match="XML 1.0"):
        write_any(seg_traj, seg_dst)
    assert seg_dst.read_text(encoding="utf-8") == "SENTINEL"

    subj_dst = tmp_path / "bad_subj.mvnx"
    subj_dst.write_text("SENTINEL", encoding="utf-8")
    subj_traj = _sample_trajectory()
    subj_traj.id = f"Subj{bad_char}ID"
    with pytest.raises(ValueError, match="XML 1.0"):
        write_any(subj_traj, subj_dst)
    assert subj_dst.read_text(encoding="utf-8") == "SENTINEL"


@pytest.mark.parametrize(
    "labels",
    [("Hand\n", "RightHand"), ("\tHand", "RightHand"), ("Hand ", "RightHand")],
)
def test_mvnx_sink_rejects_leading_or_trailing_whitespace_labels(
    tmp_path: Path, labels: tuple[str, str]
) -> None:
    dst = tmp_path / "edge_ws.mvnx"
    dst.write_text("SENTINEL", encoding="utf-8")
    traj = _sample_trajectory(labels=labels)
    with pytest.raises(ValueError, match="whitespace"):
        write_any(traj, dst)
    assert dst.read_text(encoding="utf-8") == "SENTINEL"


def test_mvnx_sink_names_the_subject_and_refuses_unwritable_names(
    tmp_path: Path,
) -> None:
    out = tmp_path / "subject.mvnx"
    traj = _sample_trajectory()
    traj.subject_id = "S01"
    write_any(traj, out)
    subject = ET.fromstring(out.read_text(encoding="utf-8")).find("subject")
    assert subject is not None
    assert subject.attrib["label"] == "S01"

    traj.subject_id = "S\x0001"
    with pytest.raises(ValueError, match="subject label"):
        write_any(traj, out)

    traj.subject_id = " S01"
    with pytest.raises(ValueError, match="subject label"):
        write_any(traj, out)


def test_mvnx_sink_writes_time_since_start_not_a_unix_date(tmp_path: Path) -> None:
    """In MVNX ``time`` counts from the start; ``ms`` is a Unix date we don't have."""
    out = tmp_path / "time.mvnx"
    traj = _sample_trajectory()
    traj.frames[2].timestamp = 0.0205
    write_any(traj, out)
    frames = ET.fromstring(out.read_text(encoding="utf-8")).findall(".//frame")
    assert [f.attrib["time"] for f in frames] == ["0", "10", "20.5"]
    assert all("ms" not in f.attrib for f in frames)
    assert MVNXAdapter().load(out).frames[2].timestamp == pytest.approx(0.0205)
