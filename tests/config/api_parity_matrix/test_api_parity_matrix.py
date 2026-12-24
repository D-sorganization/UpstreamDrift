"""Contract tests for the generated API parity matrix (issue #17267)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from src.config import api_parity_matrix
from src.config.api_parity_matrix import KLASSES, ParityRow, build_parity_matrix

from scripts.generate_api_parity_matrix import main

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
QT_IMPORT = "from PyQt6.QtWidgets import QWidget\n"
API_PATH = "src/api/routes/demo.py"
QT_PATH = "src/launchers/demo.py"


def _tile(tile_id: str, mode: str | None = "unavailable", **extra: Any) -> dict:
    tile = {"id": tile_id, "name": tile_id.title(), "category": "tool"}
    tile |= {"type": "special_app", "path": ""}
    if mode is not None:
        tile["web"] = {"mode": mode}
    return tile | extra


def _entry(tile_id: str, **paths: str) -> dict:
    return {"title": tile_id, "status": "parity", "tiles": [tile_id], **paths}


def _repo(root: Path, tiles: list[dict], *entries: dict) -> Path:
    config = root / "src" / "config"
    config.mkdir(parents=True, exist_ok=True)
    features = {f"feature.{i}": entry for i, entry in enumerate(entries)}
    for name, payload in (
        ("launcher_manifest.json", {"tiles": tiles}),
        ("feature_parity.json", {"features": features}),
    ):
        (config / name).write_text(json.dumps(payload), encoding="utf-8")
    return root


def _source(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _only_row(root: Path) -> ParityRow:
    (row,) = build_parity_matrix(root).rows
    return row


@pytest.mark.parametrize(
    ("mode", "paths", "klass"),
    [
        ("native-window", {"pyqt": QT_PATH, "api": API_PATH}, "pyqt6_only"),
        ("unavailable", {"pyqt": QT_PATH}, "pyqt6_only"),
        ("route", {"pyqt": QT_PATH}, "web_and_pyqt6"),
        ("route", {"api": API_PATH}, "web_only"),
        ("unavailable", {"api": API_PATH}, "api_only"),
        ("unavailable", {}, "unserved"),
    ],
)
def test_klass_derivation(tmp_path: Path, mode: str, paths: dict, klass: str) -> None:
    root = _repo(tmp_path, [_tile("demo", mode)], _entry("demo", **paths))
    row = _only_row(root)
    assert row.klass == klass
    assert row.web == mode
    assert row.api == ("served" if "api" in paths else "none")
    assert row.api_evidence == ((API_PATH,) if "api" in paths else ())
    assert row.pyqt6_evidence == ((QT_PATH,) if "pyqt" in paths else ())


def test_api_backed_tile_is_served_without_a_registry_entry(tmp_path: Path) -> None:
    tile = _tile("demo", type="api_backed", path=API_PATH)
    row = _only_row(_repo(tmp_path, [tile]))
    assert (row.api, row.api_evidence) == ("served", (API_PATH,))


@pytest.mark.parametrize(
    ("text", "state"),
    [
        (QT_IMPORT, "present"),
        ("def f():\n    import PyQt6.QtCore as core\n", "present"),
        ("# from PyQt6 import QtCore\n", "none"),
        ('NAME = "import PyQt6"\n', "none"),
        ('"""Runs without a GUI,\nfrom PyQt6 or any other toolkit."""\n', "none"),
    ],
)
def test_static_scan_of_the_tile_package(tmp_path: Path, text: str, state: str) -> None:
    root = _repo(tmp_path, [_tile("demo", path="src/tools/demo/__main__.py")])
    _source(root, "src/tools/demo/__main__.py", "")
    _source(root, "src/tools/demo/ui/panel.py", text)
    _source(root, "src/tools/other/gui.py", QT_IMPORT)
    row = _only_row(root)
    assert row.pyqt6 == state
    expected = ("src/tools/demo/ui/panel.py",) if state == "present" else ()
    assert row.pyqt6_evidence == expected


@pytest.mark.parametrize(
    "path",
    [
        "src/tools/demo.py",
        "src/launchers/demo.py",
        "src/tools/missing/gui.py",
        "src/tools/../tools/other/gui.py",
        "docs/other/gui.py",
        "tools://src/other/gui.py",
    ],
)
def test_scan_never_leaves_the_tile_package(tmp_path: Path, path: str) -> None:
    root = _repo(tmp_path, [_tile("demo", path=path)])
    _source(root, "src/tools/demo.py", "")
    _source(root, "src/launchers/demo.py", "")
    for other in ("src/tools/other", "src/launchers", "docs/other"):
        _source(root, f"{other}/gui.py", QT_IMPORT)
    assert _only_row(root).pyqt6 == "none"


def test_file_in_a_shared_directory_is_scanned_on_its_own(tmp_path: Path) -> None:
    root = _repo(tmp_path, [_tile("demo", path=QT_PATH)])
    _source(root, QT_PATH, QT_IMPORT)
    _source(root, "src/launchers/another.py", QT_IMPORT)
    assert _only_row(root).pyqt6_evidence == (QT_PATH,)


def test_missing_web_block_is_unavailable(tmp_path: Path) -> None:
    assert _only_row(_repo(tmp_path, [_tile("demo", None)])).web == "unavailable"


def test_registry_entry_for_an_unknown_tile_is_ignored(tmp_path: Path) -> None:
    root = _repo(tmp_path, [_tile("demo")], _entry("ghost", pyqt=QT_PATH))
    assert _only_row(root).klass == "unserved"


@pytest.mark.parametrize(
    ("tiles", "message"),
    [
        ([_tile("demo", "hologram")], "demo.*hologram"),
        ([_tile("demo"), _tile("demo")], "Duplicate.*demo"),
        ([_tile("")], "non-empty"),
    ],
)
def test_invalid_manifest_is_rejected(
    tmp_path: Path, tiles: list[dict], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_parity_matrix(_repo(tmp_path, tiles))


def test_cli_output_is_deterministic_and_report_only(tmp_path: Path) -> None:
    tiles = [_tile("zeta"), _tile("alpha", "native-window")]
    root = _repo(tmp_path / "repo", tiles, _entry("alpha", pyqt=QT_PATH))
    matrix = build_parity_matrix(root)
    assert [row.tile_id for row in matrix.rows] == ["alpha", "zeta"]
    assert matrix.to_json_dict() == build_parity_matrix(root).to_json_dict()
    assert str(tmp_path) not in json.dumps(matrix.to_json_dict())

    outputs = []
    for name in ("first", "second"):
        out_dir = tmp_path / name / "nested"
        assert main(["--out-dir", str(out_dir)]) == 0
        outputs.append({p.name: p.read_bytes() for p in out_dir.iterdir()})
    assert outputs[0] == outputs[1]
    assert set(outputs[0]) == {"api_parity_matrix.json", "api_parity_matrix.md"}
    assert str(REPO_ROOT).encode() not in b"".join(outputs[0].values())


def test_real_tree_invariants() -> None:
    manifest = REPO_ROOT / "src" / "config" / "launcher_manifest.json"
    tiles = json.loads(manifest.read_text(encoding="utf-8"))["tiles"]
    matrix = build_parity_matrix()
    summary = matrix.to_json_dict()["summary"]

    assert [row.tile_id for row in matrix.rows] == sorted(t["id"] for t in tiles)
    assert set(summary["klass"]) == set(KLASSES)
    assert sum(summary["klass"].values()) == len(tiles)
    assert summary["pyqt6_only_rows"] == summary["klass"]["pyqt6_only"]
    expected = Counter(t.get("web", {}).get("mode", "unavailable") for t in tiles)
    assert {k: v for k, v in summary["web"].items() if v} == dict(expected)
    markdown = matrix.render_markdown()
    assert all(markdown.count(f"| `{t['id']}` |") == 1 for t in tiles)


def test_module_does_not_import_pyqt6() -> None:
    source = Path(api_parity_matrix.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(?:from|import)\s+PyQt6", source, re.MULTILINE)
