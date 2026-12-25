"""Contract tests for the generated PyQt6 retirement checklist (issue #17323)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from src.config import pyqt6_retirement
from src.config.api_parity_matrix import build_parity_matrix
from src.config.pyqt6_retirement import CRITERIA, RetirementRow, build_checklist

from scripts import generate_pyqt6_retirement_checklist as generator

pytestmark = pytest.mark.unit

TEST_PATH = "tests/test_demo.py"
PROOF = {"tests": [TEST_PATH], "pull_request": 7}
ALL_MET = dict.fromkeys(CRITERIA, PROOF)


def _write(root: Path, relative: str, payload: Any) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _repo(root: Path, evidence: Any, web: str = "route", **ledger: Any) -> Path:
    """Build a repo with PyQt6 tiles ``demo`` and ``alpha`` and web-only ``plain``."""
    ids = ("demo", "plain", "alpha")
    tiles = [{"id": tile_id, "web": {"mode": web}} for tile_id in ids]
    entry = {"title": "Demo", "status": "parity", "tiles": ["demo", "alpha"]}
    features = {"feature.demo": entry | {"pyqt": "src/launchers/demo.py"}}
    base = {"schema_version": 1, "criteria": list(CRITERIA), "tiles": evidence}
    _write(root, "src/config/launcher_manifest.json", {"tiles": tiles})
    _write(root, "src/config/feature_parity.json", {"features": features})
    _write(root, "src/config/pyqt6_retirement.json", base | ledger)
    _write(root, TEST_PATH, "")
    _write(root, "src/notes.py", "")
    return root


def _demo(root: Path) -> RetirementRow:
    return {row.tile_id: row for row in build_checklist(root).rows}["demo"]


def test_real_tree_lists_every_pyqt6_tile_once_and_none_is_eligible() -> None:
    checklist = build_checklist()
    expected = [r.tile_id for r in build_parity_matrix().rows if r.pyqt6 == "present"]
    assert expected and [row.tile_id for row in checklist.rows] == expected
    assert not any(row.eligible or row.met_count for row in checklist.rows)
    markdown = checklist.render_markdown()
    assert all(markdown.count(f"\n| `{t}` ") == 1 for t in expected)


def test_committed_checklist_is_fresh() -> None:
    committed = generator.CHECKLIST_PATH.read_text(encoding="utf-8")
    assert committed == build_checklist().render_markdown(), (
        "Stale. Run: python3 -m scripts.generate_pyqt6_retirement_checklist"
    )


def test_document_states_the_retirement_rule() -> None:
    text = " ".join(build_checklist().render_markdown().split())
    assert "Nothing retires by date" in text
    assert "`eligible` is not approval" in text
    assert "its own pull request and stays owner-gated per tool" in text
    assert "cannot verify that a pull request is merged" in text
    assert "## Recording Evidence" in text


def test_only_pyqt6_tiles_are_listed_sorted_and_start_unmet(tmp_path: Path) -> None:
    rows = build_checklist(_repo(tmp_path, {})).rows
    assert [row.tile_id for row in rows] == ["alpha", "demo"]
    assert [(row.met_count, row.eligible) for row in rows] == [(0, False)] * 2


@pytest.mark.parametrize("web", ["route", "native-window", "unavailable"])
def test_eligible_needs_all_criteria_and_a_web_route(tmp_path: Path, web: str) -> None:
    root = _repo(tmp_path, {"demo": ALL_MET}, web)
    row = _demo(root)
    assert (row.met_count, row.eligible) == (5, web == "route")
    assert build_checklist(root).summary()["eligible"] == int(web == "route")


@pytest.mark.parametrize("criterion", CRITERIA)
@pytest.mark.parametrize(
    "partial", [{}, {"tests": [TEST_PATH]}, {"pull_request": 7}, PROOF | {"tests": []}]
)
def test_one_gap_blocks_a_tile(tmp_path: Path, criterion: str, partial: dict) -> None:
    row = _demo(_repo(tmp_path, {"demo": ALL_MET | {criterion: partial}}))
    assert (row.met_count, row.eligible) == (4, False)
    assert [e.criterion for e in row.evidence if not e.met] == [criterion]


def _cancellation(**record: Any) -> dict:
    return {"demo": {"cancellation": PROOF | record}}


@pytest.mark.parametrize(
    ("evidence", "message"),
    [
        ({"ghost": ALL_MET}, "unknown tile.*ghost"),
        ({"plain": ALL_MET}, "plain.*no PyQt6 surface"),
        ({"plain": {}}, "plain.*no PyQt6 surface"),
        ({"demo": {"vibes": PROOF}}, "demo.*unknown criterion.*vibes"),
        ({"demo": []}, "demo.*object"),
        ([], "tiles.*object"),
        ({"demo": {"cancellation": 7}}, "cancellation.*object"),
        (_cancellation(pr=1), "cancellation.*unknown key.*pr"),
        *[
            (_cancellation(pull_request=number), "demo.*cancellation.*positive int")
            for number in (0, -3, True, 7.0, "7", None)
        ],
        (_cancellation(tests=["tests/test_gone.py"]), "cancellation.*not exist"),
        (_cancellation(tests=["tests"]), "cancellation.*not exist"),
        (_cancellation(tests=["src/notes.py"]), "cancellation.*not a test file"),
        (_cancellation(tests=[""]), "cancellation.*non-empty string"),
        (_cancellation(tests=TEST_PATH), "cancellation.*list"),
    ],
)
def test_invalid_evidence(tmp_path: Path, evidence: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_checklist(_repo(tmp_path, evidence))


@pytest.mark.parametrize("kind", ["parent", "symlink", "absolute"])
def test_evidence_path_must_stay_in_the_repo(tmp_path: Path, kind: str) -> None:
    root = tmp_path / "repo"
    paths = {"parent": "../test_outside.py", "symlink": "tests/test_link.py"}
    path = paths.get(kind, str(root / TEST_PATH))
    _repo(root, _cancellation(tests=[path]))
    _write(tmp_path, "test_outside.py", "")
    (root / "tests/test_link.py").symlink_to(tmp_path / "test_outside.py")
    with pytest.raises(ValueError, match="escapes"):
        build_checklist(root)


@pytest.mark.parametrize(
    "ledger",
    [{"schema_version": 2}, {"schema_version": True}, {"criteria": CRITERIA[:4]}],
)
def test_invalid_ledger_header_is_rejected(tmp_path: Path, ledger: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(ledger))):
        build_checklist(_repo(tmp_path, {}, **ledger))


def test_output_is_deterministic_without_absolute_paths(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"demo": ALL_MET})
    first, second = (
        json.dumps(checklist.to_json_dict()) + checklist.render_markdown()
        for checklist in (build_checklist(root), build_checklist(root))
    )
    assert first == second
    assert str(tmp_path) not in first


def test_cli_check_reports_a_stale_file_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "checklist.md"
    monkeypatch.setattr(generator, "CHECKLIST_PATH", target)
    assert generator.main(["--check"]) == 1
    assert not target.exists()
    assert generator.main([]) == 0
    assert generator.main(["--check"]) == 0


def test_loader_does_not_import_pyqt6() -> None:
    source = Path(pyqt6_retirement.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(?:from|import)\s+PyQt6", source, re.MULTILINE)
