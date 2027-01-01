"""Malformed, independently resealed WP4a packages for the shaft adapter (#17997)."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.showcase.shaft_report_adapter import (
    ShaftReportAdapterError,
    load_shaft_report_section,
)

pytestmark = pytest.mark.unit
Package = tuple[Path, dict[str, Any]]
_SHAFT = "shaft_flex"
_FILES = ("plot.png", "table.csv", "FO.png", "DTL.png", "FO_clip.mp4", "DTL_clip.mp4")


def _asset(root: Path, preset: str, run: str, filename: str) -> dict[str, Any]:
    rel = f"{preset}/{run}/{filename}"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"station_m,bend_mm\n0,0\n" if path.suffix == ".csv" else b"x"
    path.write_bytes(data)
    return {
        "preset_id": preset,
        "run_id": run,
        "view": path.stem,
        "rel_path": rel,
        "sha256": hashlib.sha256(data).hexdigest(),
        "byte_size": len(data),
    }


def _seal(path: Path, body: dict[str, Any]) -> str:
    def encode(record: dict[str, Any]) -> bytes:
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()

    digest = hashlib.sha256(encode(body)).hexdigest()
    path.write_bytes(encode({**body, "manifest_sha256": digest}))
    return digest


def _read(path: Path, pin: str, *, root: Path | None = None) -> None:
    load_shaft_report_section(
        path, root or path.parent, expected_manifest_sha256=pin, preset_id=_SHAFT
    )


@pytest.fixture
def package(tmp_path: Path) -> Package:
    root = tmp_path / "package"
    other = [f"preset_{i}" for i in range(8)]
    assets = [
        _asset(root, _SHAFT, run, name)
        for run in ("L", "A", "R", "S", "rigid_twin")
        for name in _FILES
    ]
    assets.extend(_asset(root, p, "default", "FO.mp4") for p in other)
    body = {
        "schema_version": "1.0",
        "commit_sha": "a" * 40,
        "preset_ids": [_SHAFT, *other],
        "assets": assets,
    }
    path = root / "showcase_manifest.json"
    _read(path, _seal(path, body))  # Positive control before every mutation.
    return path, body


@pytest.mark.parametrize(
    "change",
    ("run", "role", "clip-labelled-still", "path", "comparison")
    + ("commit", "size", "schema", "deep", "nan", "key"),
)
def test_resealed_invalid_records(package: Package, change: str) -> None:
    path, body = package
    rows = body["assets"]
    if change == "run":
        body["assets"] = [r for r in rows if r["run_id"] != "rigid_twin"]
    elif change == "role":
        rows.append(dict(_asset(path.parent, _SHAFT, "L", "second.png"), view="FO"))
    elif change == "clip-labelled-still":
        rows[2] = _asset(path.parent, _SHAFT, "L", "FO_clip.png")
        rows[4] = _asset(path.parent, _SHAFT, "L", "FO_clip_slow.mp4")
    elif change == "path":
        rows[2]["rel_path"] = rows[0]["rel_path"]
    elif change == "comparison":
        # Preserve nine canonical presets and complete asset coverage.
        rows.append(_asset(path.parent, "ninth", "default", "FO.mp4"))
        body["preset_ids"].append("ninth")
        body["comparison_ids"] = [_SHAFT]
    elif change == "commit":
        body["commit_sha"] = "x" * 40
    elif change == "size":
        rows[0]["byte_size"] = True  # Numerically equals the actual one byte.
    elif change == "schema":
        body["schema_version"] = "1.1"
    elif change == "deep":
        body["nested"] = json.loads("[" * 20 + "0" + "]" * 20)
    elif change == "nan":
        rows[0]["byte_size"] = float("nan")
    pin = _seal(path, body)
    if change == "key":
        raw = path.read_bytes()
        key = b'"byte_size":1,'
        path.write_bytes(raw.replace(key, key * 2, 1))
    with pytest.raises(ShaftReportAdapterError):
        _read(path, pin)


@pytest.mark.parametrize(
    "alias", ["absolute", "traversal", "symlink", "case", "outside"]
)
def test_unsafe_paths_even_with_matching_bytes(package: Package, alias: str) -> None:
    path, body = package
    root, row = path.parent, body["assets"][0]
    if alias == "outside":
        path = root.parent / path.name
    elif alias == "absolute":
        row["rel_path"] = str(root / row["rel_path"])
    elif alias == "traversal":
        (root.parent / "plot.png").write_bytes(b"x")
        row["rel_path"] = "../plot.png"
    elif alias == "symlink":
        link, target = root / "alias", root / _SHAFT / "L"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if sys.platform != "win32" or exc.winerror != 1314:
                raise
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        row["rel_path"] = "alias/plot.png"
    else:
        row["rel_path"] = f"{_SHAFT}/L/fo.png"  # FO.png already in the inventory.
        (root / row["rel_path"]).write_bytes(b"x")
    pin = _seal(path, body)
    with pytest.raises(ShaftReportAdapterError):
        _read(path, pin, root=root)


@pytest.mark.parametrize(
    "raw",
    [b"null", b"[]", b"{", b"\xff", b"[" * 1500 + b"]" * 1500],
    ids=["null", "list", "truncated", "encoding", "recursive"],
)
def test_malformed_manifest_boundary(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "showcase_manifest.json"
    path.write_bytes(raw)
    with pytest.raises(ShaftReportAdapterError):
        _read(path, hashlib.sha256(raw).hexdigest())
