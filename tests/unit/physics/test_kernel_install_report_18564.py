"""A missing or stale ``upstream_physics`` kernel fails clearly (#18564)."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
from src.shared.python.physics import rust_kernel

from scripts.ci import check_physics_revision as revision_check
from scripts.ci import verify_installation

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _module(revision: int | None) -> types.ModuleType:
    module = types.ModuleType("upstream_physics")
    if revision is not None:
        module.PHYSICS_REVISION = revision
    return module


def test_install_step_names_the_exact_commands() -> None:
    assert "python -m pip install maturin" in rust_kernel.INSTALL_STEP
    assert (
        "python -m maturin develop --release --features python "
        "-m rust_core/upstream-physics/Cargo.toml"
    ) in rust_kernel.INSTALL_STEP


@pytest.mark.parametrize(
    ("module", "reason"),
    [
        (None, "not installed"),
        (_module(None), "revision 0"),
        (_module(2), "revision 2"),
    ],
)
def test_problem_names_reason_and_install_step(module, reason) -> None:
    problem = rust_kernel.describe_kernel_problem(module)
    assert problem is not None
    assert reason in problem
    assert "PHYSICS_REVISION >= 3" in problem
    assert rust_kernel.INSTALL_STEP in problem


def test_current_kernel_has_no_problem() -> None:
    assert rust_kernel.describe_kernel_problem(_module(3)) is None


def test_entry_points_raise_the_install_step(monkeypatch) -> None:
    monkeypatch.setattr(rust_kernel, "_RUST_AVAILABLE", False)
    with pytest.raises(RuntimeError) as excinfo:
        rust_kernel.require_rust_kernel()
    assert rust_kernel.INSTALL_STEP in str(excinfo.value)


@pytest.mark.parametrize(
    ("module", "allow_missing", "ok"),
    [
        (None, False, False),
        (None, True, True),
        (_module(2), False, False),
        (_module(2), True, False),
        (_module(3), False, True),
    ],
)
def test_verify_installation_reports_kernel(module, allow_missing, ok) -> None:
    passed, message = verify_installation.check_physics_kernel(
        load=lambda: module, allow_missing=allow_missing
    )
    assert passed is ok
    if module is None or module.PHYSICS_REVISION < 3:
        assert rust_kernel.INSTALL_STEP in message


def test_simulator_window_reports_problem_on_open(monkeypatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    gui = pytest.importorskip("src.tools.ball_flight_gui.gui")
    app = widgets.QApplication.instance() or widgets.QApplication([])
    monkeypatch.setattr(rust_kernel, "_RUST_AVAILABLE", False)
    widget = gui.BallFlightWidget()
    try:
        assert rust_kernel.INSTALL_STEP in widget._results_text.toPlainText()
    finally:
        widget.cleanup()
        widget.deleteLater()
        app.processEvents()


def test_repository_revisions_are_consistent() -> None:
    assert revision_check.find_problems(revision_check.read_state(REPO_ROOT)) == []


def _state(**changes) -> revision_check.RevisionState:
    values = {
        "crate_revision": 3,
        "python_required": 3,
        "crate_version": "2.1.3",
        "wheel_version": "2.1.3",
        "ledger": {3: "2.1.3"},
    }
    values.update(changes)
    return revision_check.RevisionState(**values)


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"python_required": 2}, "MIN_PHYSICS_REVISION"),
        ({"crate_revision": 4, "python_required": 4}, "not recorded"),
        (
            {
                "crate_revision": 4,
                "python_required": 4,
                "ledger": {3: "2.1.3", 4: "2.1.3"},
            },
            "bump the crate version",
        ),
        ({"wheel_version": "2.1.4"}, "pyproject.toml"),
        ({"ledger": {3: "2.2.0"}}, "older than"),
    ],
)
def test_revision_check_rejects(changes, fragment) -> None:
    problems = revision_check.find_problems(_state(**changes))
    assert any(fragment in problem for problem in problems), problems


def test_revision_check_accepts_bumped_revision() -> None:
    state = _state(
        crate_revision=4,
        python_required=4,
        crate_version="2.2.0",
        wheel_version="2.2.0",
        ledger={3: "2.1.3", 4: "2.2.0"},
    )
    assert revision_check.find_problems(state) == []
