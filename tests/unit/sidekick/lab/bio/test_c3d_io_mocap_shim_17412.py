"""Unit tests for the lazy ``load_mocap_any`` shim in ``sidekick.lab.bio._c3d_io`` (#17412)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sidekick.lab.bio import _c3d_io as io_mod

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[5]

_SYNTHETIC_TRC = "\n".join(
    [
        "PathFileType\t4\t(X/Y/Z)\tshim_test.trc",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        "100.0\t100.0\t2\t2\tmm\t100.0\t1\t2",
        "Frame#\tTime\tHEAD\t\t\tHIP\t\t\t",
        "\t\tX1\tY1\tZ1\tX2\tY2\tZ2",
        "1\t0.0\t1000\t2000\t3000\t100\t200\t300",
        "2\t0.01\t1010\t2010\t3010\t110\t210\t310",
        "",
    ]
)


def _write_trc(tmp_path: Path, name: str = "shim_test.trc") -> Path:
    path = tmp_path / name
    path.write_text(_SYNTHETIC_TRC, encoding="utf-8")
    return path


def test_importing_c3d_io_does_not_eagerly_import_motion_pipeline() -> None:
    """Importing ``_c3d_io`` must keep ``motion_pipeline`` unloaded."""
    probe = (
        "import sys; "
        "from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root / 'src' / 'shared' / 'python')); "
        "sys.path.insert(0, str(root)); "
        "from sidekick.lab.bio import _c3d_io as io_mod; "
        "mod_path = Path(io_mod.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "loaded = [m for m in sys.modules if m == 'src.shared.python.motion_pipeline' "
        "or m.startswith('src.shared.python.motion_pipeline.') "
        "or m == 'motion_pipeline' or m.startswith('motion_pipeline.')]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_legacy_load_c3d_remains_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy ``load_c3d`` contract is preserved alongside ``load_mocap_any``."""
    missing = tmp_path / "missing.c3d"
    if io_mod.ezc3d is not None:
        with pytest.raises(FileNotFoundError):
            io_mod.load_c3d(missing)

    monkeypatch.setattr(io_mod, "ezc3d", None)
    with pytest.raises(ImportError, match="ezc3d is required"):
        io_mod.load_c3d(missing)


def test_load_mocap_any_loads_synthetic_trc(tmp_path: Path) -> None:
    """``load_mocap_any`` lazily delegates to ``motion_pipeline.sources.load_any``."""
    from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

    trc_path = _write_trc(tmp_path)
    payload = io_mod.load_mocap_any(trc_path)
    assert isinstance(payload, MarkerTrajectory)
    assert payload.num_frames == 2
    assert payload.frames[0].markers["HEAD"].x == pytest.approx(1.0)


def test_load_mocap_any_accepts_str_path(tmp_path: Path) -> None:
    """String paths are normalized to ``Path`` before calling ``load_any``."""
    from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

    trc_path = _write_trc(tmp_path)
    payload = io_mod.load_mocap_any(str(trc_path))
    assert isinstance(payload, MarkerTrajectory)


def test_load_mocap_any_propagates_unverified_rw3_error(tmp_path: Path) -> None:
    """``.rw3`` captures continue to fail closed with ``UnverifiedRW3SchemaError``."""
    from src.shared.python.motion_pipeline.sources import UnverifiedRW3SchemaError

    rw3_path = tmp_path / "capture.rw3"
    rw3_path.write_bytes(b"RW3_STUB")
    with pytest.raises(UnverifiedRW3SchemaError):
        io_mod.load_mocap_any(rw3_path)


@pytest.mark.parametrize("bad_path", [True, False, 123, None, ["a.trc"]])
def test_load_mocap_any_rejects_invalid_path_types(bad_path: object) -> None:
    with pytest.raises(TypeError):
        io_mod.load_mocap_any(bad_path)  # type: ignore[arg-type]


@pytest.mark.parametrize("blank_path", ["", "   ", "\t\n"])
def test_load_mocap_any_rejects_blank_path(blank_path: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        io_mod.load_mocap_any(blank_path)


def test_load_mocap_any_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        io_mod.load_mocap_any(tmp_path / "does_not_exist.trc")


@pytest.mark.parametrize("bad_flag", [1, 0, "yes", None, []])
def test_load_mocap_any_rejects_non_bool_require_calibration(
    tmp_path: Path, bad_flag: object
) -> None:
    trc_path = _write_trc(tmp_path)
    with pytest.raises(TypeError, match="require_calibration"):
        io_mod.load_mocap_any(trc_path, require_calibration=bad_flag)  # type: ignore[arg-type]


def test_load_mocap_any_require_calibration_fails_closed_on_missing_frames(
    tmp_path: Path,
) -> None:
    """Lossy imports omitting sensor-to-segment calibration must fail closed."""
    trc_path = _write_trc(tmp_path)
    with pytest.raises(ValueError, match="sensor-to-segment calibration"):
        io_mod.load_mocap_any(trc_path, require_calibration=True)


def test_load_mocap_any_require_calibration_fails_closed_on_empty_dict(
    tmp_path: Path,
) -> None:
    trc_path = _write_trc(tmp_path)
    empty_payload = SimpleNamespace(
        metadata={"sensor_to_segment_calibration": {}},
        sensor_to_segment_calibration={},
        rigid_body_trajectory=SimpleNamespace(sensor_to_segment_calibration={}),
    )
    with patch(
        "src.shared.python.motion_pipeline.sources.load_any",
        return_value=empty_payload,
    ):
        with pytest.raises(ValueError, match="sensor-to-segment calibration"):
            io_mod.load_mocap_any(trc_path, require_calibration=True)


def test_load_mocap_any_require_calibration_fails_closed_on_blank_key(
    tmp_path: Path,
) -> None:
    trc_path = _write_trc(tmp_path)
    bad_payload = SimpleNamespace(
        metadata={"sensor_to_segment_calibration": {"  ": {"tx": 0.0}}},
    )
    with patch(
        "src.shared.python.motion_pipeline.sources.load_any",
        return_value=bad_payload,
    ):
        with pytest.raises(ValueError, match="sensor-to-segment calibration"):
            io_mod.load_mocap_any(trc_path, require_calibration=True)


@pytest.mark.parametrize("location", ["metadata", "payload", "rigid_body_trajectory"])
def test_load_mocap_any_require_calibration_accepts_non_empty_frames(
    tmp_path: Path, location: str
) -> None:
    trc_path = _write_trc(tmp_path)
    cal = {"pelvis": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}}
    if location == "metadata":
        fake_payload = SimpleNamespace(metadata={"sensor_to_segment_calibration": cal})
    elif location == "payload":
        fake_payload = SimpleNamespace(
            metadata={},
            sensor_to_segment_calibration=cal,
        )
    else:
        fake_payload = SimpleNamespace(
            metadata={},
            rigid_body_trajectory=SimpleNamespace(sensor_to_segment_calibration=cal),
        )
    with patch(
        "src.shared.python.motion_pipeline.sources.load_any",
        return_value=fake_payload,
    ):
        result = io_mod.load_mocap_any(trc_path, require_calibration=True)
    assert result is fake_payload
