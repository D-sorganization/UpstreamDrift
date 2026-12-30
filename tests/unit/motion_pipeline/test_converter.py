"""Real source fixtures through the conversion planner and CLI (#17898)."""

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from src.shared.python.motion_pipeline import converter as c, sinks, sources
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
    src = _input(tmp_path, source)
    assert sources.detect_format(src).format_name == source
    dst = tmp_path / "out" / ("capture" + sinks.get_sink(target).file_extensions[0])
    if src.is_dir():
        with pytest.raises(c.ConverterPathError):
            c.convert(src, dst)
        return
    try:
        expected = sinks.inspect_conversion(
            sources.load_any(src), target, source_path=src
        )
    except (sinks.UnsupportedSinkFormatError, sinks.LossyConversionError):
        for preview in (True, False):
            with pytest.raises(c.ConversionBlocked):
                c.convert(src, dst, dry_run=preview, allow_lossy=True)
        assert not dst.parent.exists()
        return
    assert c.convert(src, dst, dry_run=True, allow_lossy=True) == expected
    if expected.remedies:
        with pytest.raises(c.ConversionBlocked, match="--allow-lossy"):
            c.convert(src, dst, dry_run=True)
    assert not dst.parent.exists()
    if target == "c3d":
        require_ezc3d()
    actual = c.convert(src, dst, allow_lossy=True)
    assert actual.dropped_fields == expected.dropped_fields
    assert actual.fidelity == expected.fidelity


def test_tagged_roundtrip_and_consent(tmp_path: Path) -> None:
    require_ezc3d()
    src = _fixture(tmp_path)
    mid, dst = tmp_path / "encoded.c3d", tmp_path / "back.rw3"
    first = c.convert(src, mid, allow_lossy=True)
    last = c.convert(mid, dst)
    assert last.source_hash == first.source_hash
    assert last.source_sha256 == hashlib.sha256(mid.read_bytes()).hexdigest()
    assert last.transform_chain == ("c3d", "rw3")
    assert (
        sources.RW3Adapter().load(dst).rotations
        == sources.RW3Adapter().load(src).rotations
    )


def test_batch_isolation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inputs, out = tmp_path / "inputs", tmp_path / "out"
    inputs.mkdir()
    (inputs / "bad.trc").write_text("invalid")
    _write_trc(inputs)
    _fixture(inputs).rename(inputs / "tiny.rw3")
    args = ["mocap", "convert", str(inputs), str(out), "--to", "trc"]
    for flags in [["--dry-run"], []]:
        assert c.ud_main(args + flags) == 1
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


def test_lightweight_entrypoints() -> None:
    probe = f"""
import sys
import {_MODULE} as cli
assert cli.main(['--help']) == cli.ud_main(['mocap','convert','--help']) == 0
assert not set(sys.modules).intersection(
    'mujoco drake pydrake pinocchio opensim PyQt5 PyQt6 PySide2 PySide6 matplotlib fastapi'.split())
"""
    root = Path(__file__).resolve().parents[3]
    subprocess.run([sys.executable, "-c", probe], cwd=root, check=True)


@pytest.mark.parametrize("error", [TypeError(), ValueError()])
def test_sink_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(sinks, "write_any", Mock(side_effect=error))
    row = c.convert_batch(_write_trc(tmp_path), tmp_path / "x.json")["files"][0]
    assert row["status"] == "failed" and row["error"] == type(error).__name__


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10**400, "cycle", "deep"])
def test_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: Any) -> None:
    value: list[Any] = [bad]
    if bad == "cycle":
        value.append(value)
    if bad == "deep":
        for _ in range(20):
            value = [value]
    src = _write_trc(tmp_path)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    plan = sinks.ConversionPlan("exact", tuple(value), (), digest, (), digest)
    monkeypatch.setattr(sinks, "inspect_conversion", Mock(return_value=plan))
    report = c.convert_batch(src, tmp_path / "x.json", dry_run=True)
    assert report["summary"]["failed"] == 1
    json.dumps(report, allow_nan=False)


def test_contracts(tmp_path: Path) -> None:
    src = _write_trc(tmp_path)
    with pytest.raises(c.ConverterPathError):
        c.convert(src, src / "x.json", dry_run=True)
    with pytest.raises(c.ConverterPathError):
        c.convert_batch(tmp_path, tmp_path / "x.trc")
    dst = tmp_path / "x.json"
    row = c.convert_batch(src, dst)["files"][0]
    assert row["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert (
        json.loads(Path(f"{dst}.receipt.json").read_bytes())["source_sha256"]
        == row["source_sha256"]
    )


def test_exit(tmp_path: Path) -> None:
    assert c.main([str(_fixture(tmp_path)), str(tmp_path / "x.trc")]) == 2
    assert c.main([]) == 64
    invalid: Any = True
    with pytest.raises(c.ConverterConfigError):
        c.convert(invalid, tmp_path)
    with pytest.raises(c.ConverterConfigError):
        c.convert_batch(tmp_path, tmp_path, to="bogus")
