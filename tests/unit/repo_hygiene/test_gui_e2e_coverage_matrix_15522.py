"""#15522: the PyQt6 GUI E2E coverage matrix stays complete and accountable.

``docs/testing/gui_e2e_coverage_matrix_15522.json`` is the acceptance
inventory for the GUI end-to-end epic. It must register every issue-scoped
``test_*15522*.py`` module exactly once, every registered module must still
exist with real tests and a lane marker, and a non-covered surface must name
its reason (plus a tracking issue when deferred).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ISSUE = 15522
SCHEMA_VERSION = 1
ALLOWED_STATUSES = frozenset({"covered", "partial", "deferred"})
LANE_MARKERS = frozenset({"unit", "e2e"})
_SURFACE_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

REPO_ROOT = Path(__file__).resolve().parents[3]
MATRIX_PATH = REPO_ROOT / "docs/testing/gui_e2e_coverage_matrix_15522.json"


def _matrix() -> dict[str, Any]:
    assert MATRIX_PATH.is_file(), (
        f"missing GUI E2E coverage matrix: {MATRIX_PATH.relative_to(REPO_ROOT)}"
    )
    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    assert isinstance(matrix, dict), "matrix must be a JSON object"
    return matrix


def _surfaces() -> dict[str, dict[str, Any]]:
    surfaces = _matrix().get("surfaces")
    assert isinstance(surfaces, dict) and surfaces, (
        "matrix needs a non-empty 'surfaces' map"
    )
    for surface_id, entry in surfaces.items():
        assert isinstance(surface_id, str)
        assert isinstance(entry, dict), f"surface {surface_id!r} must map to an object"
    return surfaces


def _discovered_modules() -> set[str]:
    # This gate module carries both "gui_e2e" and the issue number in its name
    # but is not itself a GUI E2E module, so it never belongs in the matrix.
    self_path = Path(__file__).resolve()
    return {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "tests").rglob(f"test_*gui_e2e*{ISSUE}*.py")
        if path.resolve() != self_path
    }


def _module_markers(tree: ast.Module) -> set[str]:
    markers: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        targets = node.targets
        if not any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in targets
        ):
            continue
        for child in ast.walk(node.value):
            if (
                isinstance(child, ast.Attribute)
                and isinstance(child.value, ast.Attribute)
                and child.value.attr == "mark"
            ):
                markers.add(child.attr)
    return markers


def _test_functions(tree: ast.Module) -> list[str]:
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
    ]


def test_matrix_header_is_current() -> None:
    matrix = _matrix()
    assert matrix.get("issue") == ISSUE
    assert matrix.get("schema_version") == SCHEMA_VERSION
    floor = matrix.get("surface_floor")
    assert isinstance(floor, int) and not isinstance(floor, bool) and floor > 0
    assert len(_surfaces()) >= floor, (
        "surface count fell below the recorded floor; restore the E2E surface or "
        "lower the floor deliberately in the same change"
    )


def test_surface_entries_are_well_formed() -> None:
    for surface_id, entry in _surfaces().items():
        assert _SURFACE_ID.fullmatch(surface_id), (
            f"non-canonical surface id: {surface_id!r}"
        )
        assert isinstance(entry.get("surface"), str) and entry["surface"].strip()
        test_path = entry.get("test")
        assert (
            isinstance(test_path, str)
            and test_path.startswith("tests/")
            and test_path.endswith(".py")
        ), f"{surface_id!r} must point at a tests/ module"
        assert entry.get("status") in ALLOWED_STATUSES, (
            f"{surface_id!r} has an unknown status: {entry.get('status')!r}"
        )


def test_registered_modules_exist() -> None:
    for surface_id, entry in _surfaces().items():
        assert (REPO_ROOT / entry["test"]).is_file(), (
            f"{surface_id!r} points at a missing test module: {entry['test']}"
        )


def test_every_issue_scoped_module_is_registered_exactly_once() -> None:
    registered = [entry["test"] for entry in _surfaces().values()]
    assert len(registered) == len(set(registered)), "a test module is registered twice"
    discovered = _discovered_modules()
    assert discovered == set(registered), (
        "GUI E2E coverage matrix is out of sync with the test tree; "
        f"unregistered: {sorted(discovered - set(registered))}; "
        f"stale: {sorted(set(registered) - discovered)}"
    )


def test_registered_modules_contain_tests_with_a_lane_marker() -> None:
    for surface_id, entry in _surfaces().items():
        source = (REPO_ROOT / entry["test"]).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert _test_functions(tree), (
            f"{surface_id!r} registers a module with no test functions"
        )
        markers = _module_markers(tree)
        assert markers & LANE_MARKERS, (
            f"{surface_id!r} must declare a module-level unit or e2e lane marker"
        )


def test_non_covered_surfaces_are_accountable() -> None:
    for surface_id, entry in _surfaces().items():
        status = entry["status"]
        if status == "covered":
            continue
        assert entry.get("reason"), f"{surface_id!r} is {status} without a reason"
        if status == "deferred":
            assert isinstance(entry.get("tracking_issue"), int), (
                f"{surface_id!r} is deferred without an integer tracking_issue"
            )
