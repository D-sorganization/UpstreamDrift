"""Unit tests for the Qualisys QTM ASCII ``.tsv`` source adapter (#17412)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.contracts import MarkerTrajectory
from src.shared.python.motion_pipeline.sources import (
    AdapterContractError,
    QTMTSVAdapter,
    list_formats,
    load_any,
)

pytestmark = pytest.mark.unit

_QTM_WITH_TIME = "\n".join(
    [
        "NO_OF_FRAMES\t2",
        "NO_OF_CAMERAS\t8",
        "NO_OF_MARKERS\t2",
        "FREQUENCY\t100.0",
        "NO_OF_ANALOG\t0",
        "ANALOG_FREQUENCY\t0",
        "DESCRIPTION\tTest capture",
        "TIME_STAMP\t2026-12-25, 12:00:00.000",
        "DATA_INCLUDED\t3D",
        "MARKER_NAMES\tPELVIS\tHEAD",
        "Frame\tTime\tPELVIS X\tPELVIS Y\tPELVIS Z\tHEAD X\tHEAD Y\tHEAD Z",
        "1\t0.00\t1000.0\t2000.0\t3000.0\tNaN\tNaN\tNaN",
        "2\t0.01\t1010.0\t2010.0\t3010.0\t100.0\t200.0\t300.0",
        "",
    ]
)

_QTM_BARE_XYZ = "\n".join(
    [
        "NO_OF_FRAMES\t2",
        "NO_OF_MARKERS\t2",
        "FREQUENCY\t200",
        "UNITS\tcm",
        "MARKER_NAMES\tM1\tM2",
        "10.0\t20.0\t30.0\t\t\t",
        "15.0\t25.0\t35.0\t1.0\t2.0\t3.0",
        "",
    ]
)


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_qtm_tsv_registered_in_source_registry() -> None:
    assert "qtm_tsv" in list_formats()


def test_qtm_tsv_supports_valid_and_rejects_non_qtm(tmp_path: Path) -> None:
    good = _write(tmp_path, "trial.tsv", _QTM_WITH_TIME)
    bad_ext = _write(tmp_path, "trial.txt", _QTM_WITH_TIME)
    generic_tsv = _write(tmp_path, "table.tsv", "col_a\tcol_b\n1\t2\n")

    assert QTMTSVAdapter.supports(good) is True
    assert QTMTSVAdapter.supports(bad_ext) is False
    assert QTMTSVAdapter.supports(generic_tsv) is False
    assert QTMTSVAdapter.supports(tmp_path / "missing.tsv") is False


def test_qtm_tsv_metadata_parses_header(tmp_path: Path) -> None:
    p = _write(tmp_path, "trial.tsv", _QTM_WITH_TIME)
    md = QTMTSVAdapter().metadata(p)
    assert md.format_name == "qtm_tsv"
    assert md.fps == pytest.approx(100.0)
    assert md.frame_count == 2
    assert md.unit_system == "millimeters"


def test_qtm_tsv_metadata_rejects_bad_frequency_and_units(tmp_path: Path) -> None:
    bad_fps = _write(
        tmp_path,
        "bad_fps.tsv",
        _QTM_WITH_TIME.replace("FREQUENCY\t100.0", "FREQUENCY\t0"),
    )
    nan_fps = _write(
        tmp_path,
        "nan_fps.tsv",
        _QTM_WITH_TIME.replace("FREQUENCY\t100.0", "FREQUENCY\tnan"),
    )
    bad_units = _write(
        tmp_path,
        "bad_units.tsv",
        _QTM_BARE_XYZ.replace("UNITS\tcm", "UNITS\tinches"),
    )
    adapter = QTMTSVAdapter()
    with pytest.raises(AdapterContractError):
        adapter.metadata(bad_fps)
    with pytest.raises(AdapterContractError):
        adapter.metadata(nan_fps)
    with pytest.raises(AdapterContractError):
        adapter.metadata(bad_units)


def test_qtm_tsv_load_any_with_frame_time_and_occlusion(tmp_path: Path) -> None:
    p = _write(tmp_path, "trial.tsv", _QTM_WITH_TIME)
    traj = load_any(p)
    assert isinstance(traj, MarkerTrajectory)
    assert traj.num_frames == 2
    assert traj.metadata["source_format"] == "qtm_tsv"
    assert traj.metadata["units"] == "mm"
    assert traj.metadata["frequency_hz"] == pytest.approx(100.0)
    assert traj.frames[0].timestamp == pytest.approx(0.0)
    assert traj.frames[0].markers["PELVIS"].x == pytest.approx(1.0)
    assert traj.frames[0].markers["PELVIS"].y == pytest.approx(2.0)
    assert traj.frames[0].markers["PELVIS"].z == pytest.approx(3.0)
    assert "HEAD" not in traj.frames[0].markers
    assert traj.frames[1].timestamp == pytest.approx(0.01)
    assert traj.frames[1].markers["HEAD"].x == pytest.approx(0.1)


def test_qtm_tsv_load_bare_xyz_cm_and_blank_occlusion(tmp_path: Path) -> None:
    p = _write(tmp_path, "bare.tsv", _QTM_BARE_XYZ)
    traj = QTMTSVAdapter().load_checked(p)
    assert isinstance(traj, MarkerTrajectory)
    assert traj.num_frames == 2
    assert traj.frames[0].timestamp == pytest.approx(0.0)
    assert traj.frames[0].markers["M1"].x == pytest.approx(0.1)
    assert "M2" not in traj.frames[0].markers
    assert traj.frames[1].timestamp == pytest.approx(0.005)
    assert traj.frames[1].markers["M2"].z == pytest.approx(0.03)


@pytest.mark.parametrize(
    "bad_token",
    ["inf", "-inf", "oops"],
)
def test_qtm_tsv_rejects_non_finite_and_malformed_values(
    tmp_path: Path, bad_token: str
) -> None:
    text = _QTM_WITH_TIME.replace("1000.0", bad_token)
    p = _write(tmp_path, "bad_val.tsv", text)
    with pytest.raises(AdapterContractError):
        QTMTSVAdapter().load_checked(p)


def test_qtm_tsv_rejects_marker_count_mismatch(tmp_path: Path) -> None:
    text = _QTM_WITH_TIME.replace("NO_OF_MARKERS\t2", "NO_OF_MARKERS\t3")
    p = _write(tmp_path, "mismatch.tsv", text)
    with pytest.raises(AdapterContractError):
        QTMTSVAdapter().load_checked(p)


def test_qtm_tsv_rejects_duplicate_marker_names(tmp_path: Path) -> None:
    text = _QTM_WITH_TIME.replace(
        "MARKER_NAMES\tPELVIS\tHEAD", "MARKER_NAMES\tPELVIS\tPELVIS"
    )
    p = _write(tmp_path, "dup.tsv", text)
    with pytest.raises(AdapterContractError):
        QTMTSVAdapter().load_checked(p)


def test_qtm_tsv_rejects_non_monotonic_timestamps(tmp_path: Path) -> None:
    text = _QTM_WITH_TIME.replace("2\t0.01\t", "2\t-0.01\t")
    p = _write(tmp_path, "nonmono.tsv", text)
    with pytest.raises(AdapterContractError):
        QTMTSVAdapter().load_checked(p)
