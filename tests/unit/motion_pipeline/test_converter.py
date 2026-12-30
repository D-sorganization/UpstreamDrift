"""Real source fixtures through the conversion planner and CLI (#17898)."""

import json
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline import sinks, sources
from tests.helpers.ezc3d_support import require_ezc3d

from . import test_mvnx_adapter_17412 as mvnx
from .sources import (
    test_alphapose_json_adapter as alpha,
    test_csv_adapter as csv,
    test_deeplabcut_adapter as dlc,
    test_hrnet_json_adapter as hrnet,
    test_mediapipe_json_adapter as mediapipe,
    test_qtm_tsv_adapter_17412 as qtm,
)
from .sources.opencap_fixtures import write_opencap_session
from .sources.test_bvh_adapter import _write_bvh
from .sources.test_hmr2_adapter import _write_golden_csv
from .sources.test_openpose_json_adapter import _write_multi
from .sources.test_sto_mot_adapter import _write_sto
from .sources.test_trc_adapter import _write_trc
from .test_rw3_poses import _fixture

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[3]
_MODULE = "src.shared.python.motion_pipeline.converter"


def _input(folder: Path, name: str) -> Path:
    if name == "c3d":
        require_ezc3d()
        return sinks.write_any(
            sources.load_any(_write_trc(folder)), folder / "in.c3d"
        ).path
    builders: dict[str, Callable[[Path], Path]] = {
        "bvh": _write_bvh,
        "trc": _write_trc,
        "opensim_sto_mot": _write_sto,
        "rw3": _fixture,
        "opencap_session": write_opencap_session,
        "openpose_json": _write_multi,
        "mediapipe_json": mediapipe._write,
        "alphapose_json": alpha._write,
        "hrnet_json": hrnet._write,
        "csv": csv._write,
        "mvnx": lambda p: mvnx._write(p, mvnx._MINIMAL_MVNX),
        "qtm_tsv": lambda p: qtm._write(p, "sample.tsv", qtm._QTM_WITH_TIME),
        "deeplabcut": lambda p: dlc._write_csv(p / "dlc.csv", dlc._golden_data()),
        "hmr2": lambda p: _write_golden_csv(p / "joints3d.csv"),
    }
    return builders[name](folder)


@pytest.mark.parametrize("source", sources.list_formats())
@pytest.mark.parametrize("target", sinks.list_sinks())
def test_matrix(tmp_path: Path, source: str, target: str) -> None:
    from src.shared.python.motion_pipeline.converter import ConversionBlocked, convert

    src = _input(tmp_path, source)
    assert sources.detect_format(src).format_name == source
    dst = tmp_path / "out" / ("capture" + sinks.get_sink(target).file_extensions[0])
    payload = sources.load_any(src)
    try:
        expected = sinks.inspect_conversion(payload, target, source_path=src)
    except (TypeError, ValueError) as error:
        with pytest.raises(ConversionBlocked) as caught:
            convert(src, dst, dry_run=True)
        assert str(error) in str(caught.value)
        with pytest.raises(ConversionBlocked):
            convert(src, dst, allow_lossy=True)
        assert not dst.parent.exists()
    else:
        assert convert(src, dst, dry_run=True) == expected
        if expected.remedies:
            with pytest.raises(ConversionBlocked, match="--allow-lossy"):
                convert(src, dst)
        assert not dst.parent.exists()
        if target == "c3d":
            require_ezc3d()
        actual = convert(src, dst, allow_lossy=True)
        assert actual.fidelity == expected.fidelity
        assert actual.dropped_fields == expected.dropped_fields
        assert dst.is_file() and Path(f"{dst}.receipt.json").is_file()


def test_tagged_roundtrip_and_consent(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.converter import convert

    require_ezc3d()
    src = _fixture(tmp_path)
    mid, dst = tmp_path / "encoded.c3d", tmp_path / "back.rw3"
    first = convert(src, mid, allow_lossy=True)
    last = convert(mid, dst)
    assert last.source_hash == first.source_hash
    assert last.transform_chain == ("c3d", "rw3")
    assert (
        sources.RW3Adapter().load(dst).rotations
        == sources.RW3Adapter().load(src).rotations
    )


def test_batch_isolation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from src.shared.python.motion_pipeline.converter import ud_main

    inputs, out = tmp_path / "inputs", tmp_path / "out"
    inputs.mkdir()
    (inputs / "bad.trc").write_text("invalid")
    _write_trc(inputs)
    _fixture(inputs).rename(inputs / "tiny.rw3")
    args = ["mocap", "convert", str(inputs), str(out), "--to", "trc"]
    for flags in [["--dry-run"], []]:
        assert ud_main(args + flags) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["summary"] == {"ok": 1, "blocked": 1, "failed": 1}
        assert len(report["files"]) == 3
        assert "--allow-lossy" in report["files"][1]["error"]
        if flags:
            assert not out.exists()
    assert sorted(p.name for p in out.iterdir()) == [
        "tiny.trc.trc",
        "tiny.trc.trc.receipt.json",
    ]


def test_no_clobber_or_invented_pose(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.converter import ConversionBlocked, convert

    src = _write_trc(tmp_path)
    before = src.read_bytes()
    with pytest.raises(ConversionBlocked, match="cluster template"):
        convert(src, tmp_path / "fake.rw3", allow_lossy=True)
    with pytest.raises(FileExistsError):
        convert(src, src)
    invalid: Any = "false"
    with pytest.raises(TypeError):
        convert(src, tmp_path / "fake.csv", allow_lossy=invalid)
    assert src.read_bytes() == before


@pytest.mark.parametrize("command", ["ud", "mocap-convert"])
def test_lightweight_entrypoints(command: str) -> None:
    scripts = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"][
        "scripts"
    ]
    module, fn = scripts[command].split(":")
    args = ["mocap", "convert"] if command == "ud" else []
    probe = f"""
import sys
from {module} import {fn}
try:
    {fn}({args!r} + ['--help'])
except SystemExit as exc:
    assert exc.code == 0
assert not set(sys.modules).intersection(
    'mujoco drake pydrake pinocchio opensim PyQt5 PyQt6 PySide2 PySide6 matplotlib fastapi'.split())
"""
    run = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--dry-run" in run.stdout


def test_module_entry(tmp_path: Path) -> None:
    src = _write_trc(tmp_path)
    dst = tmp_path / "out.json"
    result = subprocess.run(
        [sys.executable, "-m", _MODULE, str(src), str(dst)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["summary"]["ok"] == 1
    assert dst.is_file()


def test_missing_channel_does_not_suggest_consent(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.converter import convert_batch

    report = convert_batch(csv._write(tmp_path), tmp_path / "markers.trc")
    row = report["files"][0]
    assert row["status"] == "blocked"
    assert "supply" in row["error"].lower() and "marker_trajectory" in row["error"]
    assert "--allow-lossy" not in row["error"]


def test_batch_refuses_file_as_folder_even_for_preview(tmp_path: Path) -> None:
    from src.shared.python.motion_pipeline.converter import convert_batch

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    _write_trc(inputs)
    with pytest.raises(ValueError, match="output folder"):
        convert_batch(inputs, _fixture(tmp_path), to="json", dry_run=True)


def test_adapter_fault_keeps_diagnostics_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from src.shared.python.motion_pipeline import converter

    class DecoderFault(Exception):
        pass

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    broken = inputs / "broken.trc"
    broken.touch()
    _write_trc(inputs)
    read = converter._read

    def decode(path: Path) -> sources.LoadedPayload:
        if path == broken:
            raise DecoderFault
        return read(path)

    monkeypatch.setattr(converter, "_read", decode)
    with caplog.at_level("DEBUG", logger=converter.__name__):
        report = converter.convert_batch(inputs, tmp_path / "out", to="json")
    assert report["summary"] == {"ok": 1, "blocked": 0, "failed": 1}
    assert report["files"][0]["error"] == "DecoderFault"
    assert any(r.exc_info and r.exc_info[0] is DecoderFault for r in caplog.records)
